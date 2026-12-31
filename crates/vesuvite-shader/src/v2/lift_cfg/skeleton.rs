use super::super::cfg::BlockId;
use super::super::contracts::{Phase, Refusal, V2Error, refuse};
use super::super::ir::{
    EffectId, ExecMask, FxMap, Invalid, Module, Op, Rounding, Scalar, SlotId, Ty, Value, ValueId,
};
use super::admit::{DefClass, DefSpec, Operand, Owner};
use super::site_cx::SiteCx;
use crate::gfx10;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Denorm {
    pub flush_input: bool,
    pub flush_output: bool,
}

/// Compile-time MODE register state at a site.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ModeState {
    pub round32: Rounding,
    pub round16_64: Rounding,
    pub denorm32: Denorm,
    pub denorm16_64: Denorm,
    pub ieee: bool,
    pub dx10_clamp: bool,
}

impl ModeState {
    /// R7: `FLOAT_MODE = 0xC0`: FP32 input and output flush, FP16/64 preserve, RNE, IEEE=0 (the RDNA2 entry profile).
    pub const CONSOLE_ENTRY: ModeState = ModeState {
        round32: Rounding::NearestEven,
        round16_64: Rounding::NearestEven,
        denorm32: Denorm {
            flush_input: true,
            flush_output: true,
        },
        denorm16_64: Denorm {
            flush_input: false,
            flush_output: false,
        },
        ieee: false,
        dx10_clamp: true,
    };
}

/// A PS export patch interpreted read-only at the original export site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PatchSite {
    pub mrt: u8,
    pub channels: u8,
    pub srcs: [Option<u8>; 4],
    pub done: bool,
    pub vm: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SiteId(pub u32);

/// A use of a reaching value at a site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Use {
    pub operand: Operand,
    pub value: ValueId,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Def {
    pub operand: Operand,
    pub owner: Owner,
    pub slot: SlotId,
    pub value: ValueId,
    pub dwords: u8,
    pub class: DefClass,
    pub lane_masked: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EffectSlot {
    pub after: EffectId,
    pub owner: Owner,
    pub slot: SlotId,
    pub value: ValueId,
}

#[derive(Debug)]
pub struct Site {
    pub offset: usize,
    pub block: BlockId,
    pub inst: u32,
    /// EXEC reaching this instruction.
    pub exec: ExecMask,
    pub mode: ModeState,
    pub uses: Vec<Use>,
    /// Each definition carries its own owner.
    pub defs: Vec<Def>,
    /// Ordered effect slots; each is ordered after the previous one.
    pub effects: Vec<EffectSlot>,
    pub patch: Option<PatchSite>,
    pub(super) prelude: Vec<ValueId>,
    /// A placed the old-value selects of this site's lane-masked definitions.
    pub(super) materialized: bool,
    /// `ModeState::bits` that differ across the paths reaching this site; `mode` holds them as entry values.
    pub(super) mode_unknown: u32,
}

impl Site {
    pub(super) fn owns(&self, who: Owner) -> bool {
        self.defs.iter().any(|d| d.owner == who) || self.effects.iter().any(|e| e.owner == who)
    }
}

/// What A knows about one instruction when it reserves the site.
pub struct SiteSpec<'a> {
    pub block: BlockId,
    pub inst: u32,
    pub exec: ExecMask,
    pub mode: ModeState,
    pub uses: Vec<Use>,
    pub defs: &'a [DefSpec],
    pub effects: &'a [Owner],
    /// The effect token the first effect slot is ordered after.
    pub after: Option<EffectId>,
}

/// The register skeleton: stable definition slots that B/C/D fill in place.
pub struct Skeleton {
    pub(super) module: Module,
    pub(super) code: Vec<(gfx10::Instruction, gfx10::Fields)>,
    pub(super) sites: Vec<Site>,
    pub(super) demands: FxMap<(ValueId, Ty), ValueId>,
    /// A's single-operand views, placed right after their operand at seal.
    pub(super) derived: Vec<(ValueId, ValueId)>,
    /// Values placed at a block's head, after its leading phis.
    pub(super) heads: Vec<(BlockId, ValueId)>,
    /// Effect slots an owner elided, rewritten to their token at seal.
    pub(super) elided: Vec<(ValueId, EffectId)>,
}

pub(super) fn data_ty(dwords: u8) -> Ty {
    match dwords {
        0 | 1 => Ty::U32,
        2 => Ty::U64,
        n => Ty::V(Scalar::U32, n),
    }
}

/// The dword vector `Compose`/`Extract` work on; `data_ty` is its register view (`U64` for two).
pub(super) fn dword_vec(dwords: u8) -> Ty {
    Ty::V(Scalar::U32, dwords)
}

pub(super) fn slot_ty(class: DefClass, dwords: u8) -> Ty {
    match class {
        DefClass::Mask => Ty::Mask,
        DefClass::Scc => Ty::BOOL,
        _ => data_ty(dwords),
    }
}

impl Skeleton {
    /// `module` holds A's blocks, terminators and pre-placed values (entry tokens, phis).
    pub fn new(module: Module, code: Vec<(gfx10::Instruction, gfx10::Fields)>) -> Self {
        Self {
            module,
            code,
            sites: Vec::new(),
            demands: FxMap::default(),
            derived: Vec::new(),
            heads: Vec::new(),
            elided: Vec::new(),
        }
    }

    pub fn module(&self) -> &Module {
        &self.module
    }

    /// Replace every data arm equal to `arm` of phi or select `copy` with an entry-placed `Op::Refused(why)`.
    pub fn refuse_arm(&mut self, copy: ValueId, arm: ValueId, why: &'static str) {
        let present = match &self.module.values[copy.index()].op {
            Op::Phi(arms) => arms.iter().any(|&(_, a)| a == arm),
            Op::Select { yes, no, .. } => *yes == arm || *no == arm,
            _ => false,
        };
        if !present {
            return;
        }
        let refused = self.entry_refused(copy, why);
        match &mut self.module.values[copy.index()].op {
            Op::Phi(arms) => {
                for (_, a) in arms.iter_mut().filter(|(_, a)| *a == arm) {
                    *a = refused;
                }
            }
            Op::Select { yes, no, .. } => {
                for a in [yes, no].into_iter().filter(|a| **a == arm) {
                    *a = refused;
                }
            }
            _ => {}
        }
    }

    /// Replace `v` with the constant `bits` a later proof has shown every reader may observe.
    pub fn settle(&mut self, v: ValueId, bits: u64) {
        let value = &mut self.module.values[v.index()];
        value.op = Op::Bits(bits);
        value.guard = None;
    }

    fn entry_refused(&mut self, copy: ValueId, why: &'static str) -> ValueId {
        let v = &self.module.values[copy.index()];
        let (offset, ty) = (v.offset, v.ty);
        let refused = self.value(offset, ty, Op::Refused(why));
        let entry = self.module.entry.0;
        self.module.blocks[entry].instructions.push(refused);
        refused
    }

    pub(super) fn value(&mut self, offset: usize, ty: Ty, op: Op) -> ValueId {
        let id = ValueId(self.module.values.len() as u32);
        self.module.values.push(Value {
            offset,
            ty,
            op,
            guard: None,
        });
        id
    }

    fn reserve(&mut self, offset: usize, ty: Ty) -> (SlotId, ValueId) {
        let value = self.value(offset, ty, Op::Bits(0));
        let slot = SlotId(value.0);
        self.module.values[value.index()].op = Op::Slot(slot);
        (slot, value)
    }

    /// `value` as `ty`: itself when already that type, else one interned retype resolved at seal.
    pub(super) fn demand(&mut self, value: ValueId, ty: Ty) -> ValueId {
        let have = &self.module.values[value.index()];
        if have.ty == ty && !matches!(have.op, Op::Slot(_)) {
            return value;
        }
        if let Some(&d) = self.demands.get(&(value, ty)) {
            return d;
        }
        let offset = have.offset;
        let d = self.value(offset, ty, Op::Bitcast(value));
        self.demands.insert((value, ty), d);
        d
    }

    /// Reserve a site with one slot per definition and one per effect, chained after `spec.after`.
    pub fn add_site(&mut self, spec: SiteSpec<'_>) -> Result<SiteId, V2Error> {
        self.add_site_with(spec, Vec::new())
    }

    pub(super) fn add_site_with(
        &mut self,
        spec: SiteSpec<'_>,
        prelude: Vec<ValueId>,
    ) -> Result<SiteId, V2Error> {
        let SiteSpec {
            block,
            inst,
            exec,
            mode,
            uses,
            defs,
            effects,
            after,
        } = spec;
        let offset = self
            .code
            .get(inst as usize)
            .ok_or(V2Error::Invalid(Invalid::Block(block)))?
            .0
            .offset;
        let defs = defs
            .iter()
            .map(|d| {
                let (slot, value) = self.reserve(offset, slot_ty(d.class, d.dwords));
                Def {
                    operand: d.operand,
                    owner: d.owner,
                    slot,
                    value,
                    dwords: d.dwords,
                    class: d.class,
                    lane_masked: d.lane_masked,
                }
            })
            .collect();
        let mut chain = after;
        let mut slots = Vec::with_capacity(effects.len());
        for &owner in effects {
            let after = chain.ok_or_else(|| refuse(Phase::Lift, "effect slot without a token"))?;
            let (slot, value) = self.reserve(offset, Ty::Effect);
            slots.push(EffectSlot {
                after,
                owner,
                slot,
                value,
            });
            chain = Some(EffectId(value));
        }
        let id = SiteId(self.sites.len() as u32);
        self.sites.push(Site {
            offset,
            block,
            inst,
            exec,
            mode,
            uses,
            defs,
            effects: slots,
            patch: None,
            prelude,
            materialized: false,
            mode_unknown: 0,
        });
        Ok(id)
    }

    pub fn site(&self, s: SiteId) -> Option<&Site> {
        self.sites.get(s.0 as usize)
    }

    /// Sites with at least one definition or effect owned by `who`.
    pub fn sites_for(&self, who: Owner) -> impl Iterator<Item = SiteId> + '_ {
        self.sites
            .iter()
            .enumerate()
            .filter(move |(_, s)| s.owns(who))
            .map(|(i, _)| SiteId(i as u32))
    }

    pub fn cx(&mut self, site: SiteId, who: Owner) -> SiteCx<'_> {
        SiteCx::new(self, site.0 as usize, who)
    }

    /// Fail on any unfilled slot, resolve retypes and elided effects, place values, compact, then verify.
    /// Values `push_at_head` queued for `block`, in the order `seal` places them after its phis.
    #[cfg(test)]
    pub fn queued_heads(&self, block: BlockId) -> Vec<ValueId> {
        self.heads.iter().filter(|&&(b, _)| b == block).map(|&(_, v)| v).collect()
    }

    pub fn seal(mut self) -> Result<Module, V2Error> {
        for site in &self.sites {
            let slots = site
                .defs
                .iter()
                .map(|d| (d.owner, d.value))
                .chain(site.effects.iter().map(|e| (e.owner, e.value)));
            for (owner, value) in slots {
                if matches!(self.module.values[value.index()].op, Op::Slot(_)) {
                    return Err(V2Error::Refused(Refusal {
                        phase: Phase::Lift,
                        offset: Some(site.offset),
                        obligation: owner.unfilled(),
                        pass: None,
                    }));
                }
            }
            if !site.materialized && site.defs.iter().any(|d| d.lane_masked) {
                return Err(V2Error::Refused(Refusal {
                    phase: Phase::Lift,
                    offset: Some(site.offset),
                    obligation: "lane-masked write materialization not implemented",
                    pass: None,
                }));
            }
        }
        let mut alias = ValueMap::new(if self.elided.is_empty() && self.demands.is_empty() {
            0
        } else {
            self.module.values.len()
        });
        for &(e, after) in &self.elided {
            alias.insert(e, after.0);
        }
        let mut deferred = std::mem::take(&mut self.derived);
        let mut demands: Vec<_> = self.demands.drain().collect();
        demands.sort_by_key(|&(_, demand)| demand);
        for ((source, ty), demand) in demands {
            let have = self.module.values[source.index()].ty;
            if have == ty {
                alias.insert(demand, source);
            } else if have.bits().is_none() || have.bits() != ty.bits() {
                return Err(Invalid::Width(demand).into());
            } else {
                deferred.push((source, demand));
            }
        }
        let resolve = |v: ValueId| alias.resolve(v);
        let mut anchors = ValueMap::new(if deferred.is_empty() { 0 } else { self.module.values.len() });
        for &(a, v) in &deferred {
            anchors.insert(v, a);
        }
        let mut block_extra = vec![0usize; self.module.blocks.len()];
        for site in &self.sites {
            if let Some(slot) = block_extra.get_mut(site.block.0) {
                *slot += site.prelude.len() + site.defs.len() + site.effects.len();
            }
        }
        for (b, &extra) in self.module.blocks.iter_mut().zip(&block_extra) {
            b.instructions.reserve(extra);
        }
        let mut scratch = SiteOrderScratch::default();
        for i in 0..self.sites.len() {
            self.site_order(i, &alias, &anchors, &mut scratch)?;
            let block = self.sites[i].block;
            let b = self
                .module
                .blocks
                .get_mut(block.0)
                .ok_or(Invalid::Block(block))?;
            b.instructions.extend_from_slice(&scratch.out);
            let id = i as u32;
            if b.sites.is_empty() {
                b.sites = id..id + 1;
            } else if b.sites.end == id {
                b.sites.end = id + 1;
            } else {
                return Err(Invalid::Region(block).into());
            }
        }
        let mut child_range: Vec<(u32, u32)> = Vec::new();
        let mut remaining_children = deferred.len();
        if !deferred.is_empty() {
            for (anchor, _) in &mut deferred {
                *anchor = resolve(*anchor);
            }
            deferred.sort_unstable_by_key(|&(a, v)| (a, v));
            child_range.resize(self.module.values.len(), (0, 0));
            let mut i = 0;
            while i < deferred.len() {
                let a = deferred[i].0;
                let start = i as u32;
                while i < deferred.len() && deferred[i].0 == a {
                    i += 1;
                }
                if let Some(slot) = child_range.get_mut(a.index()) {
                    *slot = (start, i as u32);
                }
            }
        }
        let mut head_items = std::mem::take(&mut self.heads);
        head_items.sort_by_key(|&(b, _)| b.0);
        let mut head_pos = 0;
        for (i, b) in self.module.blocks.iter_mut().enumerate() {
            let head_start = head_pos;
            while head_pos < head_items.len() && head_items[head_pos].0.0 == i {
                head_pos += 1;
            }
            let head = &head_items[head_start..head_pos];
            if head.is_empty() && deferred.is_empty() {
                continue;
            }
            let old = std::mem::take(&mut b.instructions);
            let values = &self.module.values;
            let lead = old
                .iter()
                .take_while(|v| matches!(values[v.index()].op, Op::Phi(_) | Op::DescriptorPhi(_)))
                .count();
            let mut out = Vec::with_capacity(old.len() + head.len());
            out.extend_from_slice(&old[..lead]);
            out.extend(head.iter().map(|&(_, v)| v));
            for &v in &old[..lead] {
                emit_children(
                    v,
                    &deferred,
                    &mut child_range,
                    &mut remaining_children,
                    &mut out,
                );
            }
            for &(_, v) in head {
                emit_children(
                    v,
                    &deferred,
                    &mut child_range,
                    &mut remaining_children,
                    &mut out,
                );
            }
            for &v in &old[lead..] {
                out.push(v);
                emit_children(
                    v,
                    &deferred,
                    &mut child_range,
                    &mut remaining_children,
                    &mut out,
                );
            }
            b.instructions = out;
        }
        if remaining_children > 0 {
            let anchor = deferred
                .iter()
                .find(|&&(a, _)| child_range.get(a.index()).copied() != Some((0, 0)))
                .map_or(ValueId(0), |&(a, _)| a);
            return Err(Invalid::Definition(anchor).into());
        }
        if head_pos < head_items.len() {
            return Err(Invalid::Block(head_items[head_pos].0).into());
        }
        resolve_and_compact(&mut self.module, &alias)?;
        if cfg!(any(test, debug_assertions)) {
            self.module.verify()?;
        }
        Ok(self.module)
    }

    /// Values created at site `i` into `scratch.out`, in dependency order (stable by creation), without removed ones.
    fn site_order(
        &self,
        i: usize,
        removed: &ValueMap,
        anchors: &ValueMap,
        scratch: &mut SiteOrderScratch,
    ) -> Result<(), Invalid> {
        let SiteOrderScratch {
            members,
            index,
            edges,
            pending,
            users,
            ready,
            out,
        } = scratch;
        let site = &self.sites[i];
        members.clear();
        members.extend_from_slice(&site.prelude);
        for v in site
            .defs
            .iter()
            .map(|d| d.value)
            .chain(site.effects.iter().map(|e| e.value))
        {
            if !members.contains(&v) {
                members.push(v);
            }
        }
        members.retain(|&v| removed.get(v).is_none());
        out.clear();
        let m = members.len();
        if m <= 1 {
            out.extend_from_slice(members);
            return Ok(());
        }
        index.clear();
        if m > SiteOrderScratch::LINEAR {
            index.extend(members.iter().enumerate().map(|(k, &v)| (v, k)));
        }
        let members = &*members;
        let index = &*index;
        let find = |u: ValueId| -> Option<usize> {
            if m > SiteOrderScratch::LINEAR {
                index.get(&u).copied()
            } else {
                members.iter().rposition(|&x| x == u)
            }
        };
        // Retypes and views are placed after their anchor, so a use of one depends on the anchoring member.
        let root = |mut u: ValueId| -> Option<usize> {
            for _ in 0..64 {
                if let Some(k) = find(u) {
                    return Some(k);
                }
                u = removed.get(u).or_else(|| anchors.get(u))?;
            }
            None
        };
        edges.clear();
        let mut forward = true;
        for (k, &v) in members.iter().enumerate() {
            self.module.values[v.index()].op.for_each_operand(|u| {
                if let Some(j) = root(u).filter(|&j| j != k) {
                    forward &= j < k;
                    edges.push((j, k));
                }
            });
        }
        // With every edge pointing forward, the smallest-ready-first topological order is creation order.
        if forward {
            out.extend_from_slice(members);
            return Ok(());
        }
        pending.clear();
        pending.resize(m, 0);
        if users.len() < m {
            users.resize_with(m, Vec::new);
        }
        for u in &mut users[..m] {
            u.clear();
        }
        for &(j, k) in edges.iter() {
            users[j].push(k);
            pending[k] += 1;
        }
        ready.clear();
        ready.extend((0..m).filter(|&k| pending[k] == 0).map(std::cmp::Reverse));
        while let Some(std::cmp::Reverse(k)) = ready.pop() {
            out.push(members[k]);
            for &user in &users[k] {
                pending[user] -= 1;
                if pending[user] == 0 {
                    ready.push(std::cmp::Reverse(user));
                }
            }
        }
        if out.len() != m {
            let stuck = members
                .iter()
                .zip(pending.iter())
                .find(|(_, n)| **n > 0)
                .map_or(ValueId(0), |(v, _)| *v);
            return Err(Invalid::Definition(stuck));
        }
        Ok(())
    }

    /// Run `f` over the module with each unsealed site's slots and the values it pushed placed in its block, as
    /// `seal` would place them; a retype sits beside its source. The module's block lists are restored afterwards.
    pub(crate) fn with_placed<R>(&mut self, f: impl FnOnce(&Module) -> R) -> R {
        struct Restore<'m> {
            module: &'m mut Module,
            lens: Vec<usize>,
        }
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                for (b, &len) in self.module.blocks.iter_mut().zip(&self.lens) {
                    b.instructions.truncate(len);
                }
            }
        }
        let lens = self.module.blocks.iter().map(|b| b.instructions.len()).collect();
        let guard = Restore {
            module: &mut self.module,
            lens,
        };
        let m = &mut *guard.module;
        let mut at = vec![usize::MAX; m.values.len()];
        for (b, block) in m.blocks.iter().enumerate() {
            for &id in &block.instructions {
                at[id.index()] = b;
            }
        }
        let mut site_block: FxMap<usize, usize> =
            FxMap::with_capacity_and_hasher(self.sites.len(), Default::default());
        for site in &self.sites {
            let b = site.block.0;
            site_block.entry(site.offset).and_modify(|x| if *x != b { *x = usize::MAX }).or_insert(b);
            let values = site.defs.iter().map(|d| d.value).chain(site.effects.iter().map(|e| e.value));
            for v in values {
                if let (Some(blk), Some(slot)) = (m.blocks.get_mut(b), at.get_mut(v.index())) {
                    blk.instructions.push(v);
                    *slot = b;
                }
            }
        }
        for i in 0..m.values.len() {
            if at[i] != usize::MAX || matches!(m.values[i].op, Op::Phi(_) | Op::Slot(_)) {
                continue;
            }
            let b = match m.values[i].op {
                Op::Bitcast(x) if at.get(x.index()).is_some_and(|&b| b != usize::MAX) => at[x.index()],
                _ => site_block.get(&m.values[i].offset).copied().unwrap_or(usize::MAX),
            };
            if b != usize::MAX {
                m.blocks[b].instructions.push(ValueId(i as u32));
                at[i] = b;
            }
        }
        f(&*guard.module)
    }
}

/// `Skeleton::site_order`'s buffers, reused across the sites of one seal.
#[derive(Default)]
struct SiteOrderScratch {
    members: Vec<ValueId>,
    index: FxMap<ValueId, usize>,
    edges: Vec<(usize, usize)>,
    pending: Vec<usize>,
    users: Vec<Vec<usize>>,
    ready: std::collections::BinaryHeap<std::cmp::Reverse<usize>>,
    out: Vec<ValueId>,
}

impl SiteOrderScratch {
    /// Sites at most this large find members by linear search instead of hashing.
    const LINEAR: usize = 16;
}

fn emit_children(
    v: ValueId,
    deferred: &[(ValueId, ValueId)],
    child_range: &mut [(u32, u32)],
    remaining: &mut usize,
    out: &mut Vec<ValueId>,
) {
    let Some(slot) = child_range.get_mut(v.index()) else {
        return;
    };
    let (start, end) = std::mem::replace(slot, (0, 0));
    if start == end {
        return;
    }
    *remaining -= (end - start) as usize;
    for &(_, k) in &deferred[start as usize..end as usize] {
        out.push(k);
        emit_children(k, deferred, child_range, remaining, out);
    }
}

/// Value ids keyed by value id, dense over the arena; a later insert of a key replaces the earlier one.
struct ValueMap {
    to: Vec<ValueId>,
    len: usize,
}

impl ValueMap {
    const ABSENT: ValueId = ValueId(u32::MAX);

    fn new(values: usize) -> Self {
        Self {
            to: vec![Self::ABSENT; values],
            len: 0,
        }
    }

    fn insert(&mut self, k: ValueId, v: ValueId) {
        if k.index() >= self.to.len() {
            self.to.resize(k.index() + 1, Self::ABSENT);
        }
        let slot = &mut self.to[k.index()];
        if *slot == Self::ABSENT {
            self.len += 1;
        }
        *slot = v;
    }

    fn get(&self, k: ValueId) -> Option<ValueId> {
        self.to.get(k.index()).copied().filter(|&t| t != Self::ABSENT)
    }

    fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Follow the chain from `v` to a key without an entry.
    fn resolve(&self, mut v: ValueId) -> ValueId {
        while let Some(t) = self.get(v) {
            v = t;
        }
        v
    }
}

/// Resolve every use through `removed`, then drop the removed values from the arena and renumber, in one use pass.
fn resolve_and_compact(m: &mut Module, removed: &ValueMap) -> Result<(), Invalid> {
    if removed.is_empty() {
        return Ok(());
    }
    let mut map = vec![None; m.values.len()];
    let mut next = 0u32;
    for (i, slot) in map.iter_mut().enumerate() {
        if removed.get(ValueId(i as u32)).is_some() {
            m.values[i].op = Op::Bits(0);
            m.values[i].guard = None;
        } else {
            *slot = Some(ValueId(next));
            next += 1;
        }
    }
    let mut bad = None;
    m.for_each_use_mut(|_, v| {
        let r = removed.resolve(*v);
        match map.get(r.index()).copied().flatten() {
            Some(n) => *v = n,
            None => bad = Some(r),
        }
    });
    if let Some(v) = bad {
        return Err(Invalid::Value(v));
    }
    for b in &mut m.blocks {
        for v in &mut b.instructions {
            *v = map
                .get(v.index())
                .copied()
                .flatten()
                .ok_or(Invalid::Value(*v))?;
        }
    }
    let old = std::mem::take(&mut m.values);
    m.values = old
        .into_iter()
        .zip(&map)
        .filter(|(_, keep)| keep.is_some())
        .map(|(v, _)| v)
        .collect();
    Ok(())
}
