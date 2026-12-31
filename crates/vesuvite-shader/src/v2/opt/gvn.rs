//! E: global value numbering over pure values, descriptors and loads on one memory version.
mod keys;
mod memory_ssa;
#[cfg(test)]
mod tests;

pub(super) use keys::{DescVn, IndexVn, desc_vn};
pub(super) use memory_ssa::{Domain, WriteSummary};

use super::super::cfg::{Dominance, EdgeId};
use super::super::contracts::V2Error;
use super::super::ir::{
    Address, EffectId, ExecMask, Fx, FxMap, ImageOp, IntOp, IoOp, MaskOp, MemAccess, MemFlags, MemOp, MemSpace,
    Module, Op, OpTraits, Ty, UseSite, ValueId,
};
use super::{Dirty, Forward, Tree, value_dirty_domain};
use keys::{key, same_value};
use memory_ssa::{LoadMeta, MAX_IMMUTABLE_LOAD_DOM_DIST, Version, Versions, clobbers_with_traits};
use std::cell::OnceCell;
use std::hash::{Hash, Hasher};

#[derive(Clone, Copy)]
struct TableEntry {
    hash: u64,
    prev: u32,
    kind: u8,
}

impl Default for TableEntry {
    fn default() -> Self {
        Self { hash: 0, prev: NIL, kind: KIND_PURE }
    }
}

/// Scoped value table: each power-of-2 bucket heads a chain of in-scope values, newest first, threaded through `prev`;
/// a chain mixes keys, so `find` filters it by each entry's stored hash and kind in a single cache line.
#[derive(Default)]
struct Table {
    buckets: Vec<u32>,
    mask: u64,
    entries: Vec<TableEntry>,
    /// Insertions `(bucket, id)` in dominator-tree walk order, undone newest first on scope exit.
    scope: Vec<(u32, u32)>,
}

const NIL: u32 = u32::MAX;
const MULTI: u32 = u32::MAX - 1;
const NO_LOC: (u32, u32) = (u32::MAX, u32::MAX);

impl Table {
    fn reset(&mut self, n: usize) {
        if !self.scope.is_empty() {
            self.unwind(0);
        }
        let len = (n / 2).next_power_of_two().max(64);
        if self.buckets.len() < len {
            self.buckets.resize(len, NIL);
        }
        self.mask = len as u64 - 1;
        if self.entries.len() < n {
            self.entries.resize(n, TableEntry::default());
        }
    }

    #[inline(always)]
    fn bucket(&self, k: u64) -> usize {
        ((k ^ (k >> 32)) & self.mask) as usize
    }

    /// The newest in-scope value under `(k, kind)` that `same` accepts.
    #[inline]
    fn find(&self, k: u64, kind: u8, mut same: impl FnMut(ValueId) -> bool) -> Option<ValueId> {
        let mut at = self.buckets[self.bucket(k)];
        while at != NIL {
            let e = self.entries[at as usize];
            if e.hash == k && e.kind == kind && same(ValueId(at)) {
                return Some(ValueId(at));
            }
            at = e.prev;
        }
        None
    }

    #[inline]
    fn insert(&mut self, k: u64, kind: u8, id: ValueId) {
        let b = self.bucket(k);
        let idx = id.index();
        self.entries[idx] = TableEntry { hash: k, prev: self.buckets[b], kind };
        self.buckets[b] = id.0;
        self.scope.push((b as u32, id.0));
    }

    #[inline]
    fn unwind(&mut self, mark: usize) {
        if self.scope.len() == mark {
            return;
        }
        for &(b, id) in self.scope[mark..].iter().rev() {
            self.buckets[b as usize] = self.entries[id as usize].prev;
        }
        self.scope.truncate(mark);
    }
}

#[inline(always)]
fn sort_commutative(op: &mut Op) {
    match op {
        Op::Int(o, args)
            if matches!(
                o,
                IntOp::Add
                    | IntOp::Mul
                    | IntOp::And
                    | IntOp::Or
                    | IntOp::Xor
                    | IntOp::Nand
                    | IntOp::Nor
                    | IntOp::Xnor
                    | IntOp::Min { .. }
                    | IntOp::Max { .. }
                    | IntOp::MulHi { .. }
            ) =>
        {
            if let [a, b] = args.as_mut_slice()
                && *b < *a
            {
                std::mem::swap(a, b);
            }
        }
        Op::Mask(o, args)
            if matches!(
                o,
                MaskOp::And | MaskOp::Or | MaskOp::Xor | MaskOp::Nand | MaskOp::Nor | MaskOp::Xnor
            ) =>
        {
            if let [a, b] = args.as_mut_slice()
                && *b < *a
            {
                std::mem::swap(a, b);
            }
        }
        _ => {}
    }
}

/// Resolve operands (never provenance sites, F266) and order commutative pairs; true when an operand was forwarded.
#[inline]
fn canonicalize(m: &mut Module, fwd: &Forward, id: ValueId) -> bool {
    if !fwd.any() {
        sort_commutative(&mut m.values[id.index()].op);
        return false;
    }
    let mut rewrote = false;
    let v = &m.values[id.index()];
    let skip_uses = v.guard.is_none()
        && matches!(
            v.op,
            Op::Bits(_)
                | Op::Input(_)
                | Op::Sys(_)
                | Op::Slot(_)
                | Op::EntryEffect
                | Op::EntryExec
                | Op::Refused(_)
                | Op::Descriptor(_)
                | Op::DescriptorPhi(_)
        );
    if !skip_uses {
        m.for_each_value_use_mut(id, |site, u| {
            if !matches!(site, UseSite::ProvenanceIndex(_) | UseSite::DescArm(..)) {
                let to = fwd.get(*u);
                rewrote |= to != *u;
                *u = to;
            }
        });
    }
    sort_commutative(&mut m.values[id.index()].op);
    rewrote
}

/// Loads that may be merged with an identical earlier load on the same memory version.
#[inline]
fn mergeable_load_with_traits(a: &MemAccess, t: OpTraits) -> bool {
    matches!(a.op, MemOp::Load | MemOp::Image(ImageOp::Load { .. }))
        && !t.volatile
        && !t.derivative
        && !t.helper_sensitive
        && !t.collective
        && a.space != MemSpace::Private
        && !a.flags.glc
        && !a.flags.dlc
}

#[inline(always)]
fn pack_mem_flags(f: MemFlags) -> u64 {
    let MemFlags { glc, slc, dlc, swizzled, d16, unorm, a16, tfe, lwe, byte, non_uniform, inferred_kind, unsynced: _ } = f.identity();
    u64::from(glc)
        | (u64::from(slc) << 1)
        | (u64::from(dlc) << 2)
        | (u64::from(swizzled) << 3)
        | (u64::from(d16) << 4)
        | (u64::from(unorm) << 5)
        | (u64::from(a16) << 6)
        | (u64::from(tfe) << 7)
        | (u64::from(lwe) << 8)
        | (u64::from(byte) << 9)
        | (u64::from(non_uniform) << 10)
        | (u64::from(inferred_kind) << 11)
}

/// Fx hash of a mergeable load without `after` (domain/version replace it) and without `lanes` for wave-level reads.
fn load_key(ty: Ty, guard: Option<ExecMask>, a: &MemAccess, wave: bool, domain: Domain, at: Version) -> u64 {
    let mut h = Fx::default();
    (ty, guard, a.op, a.space, a.descriptor, a.sampler, a.result, a.guard, domain, at).hash(&mut h);
    let fmt_bits = a.format.map_or(0u64, |f| 0x100 | u64::from(f));
    h.write_u64(pack_mem_flags(a.flags) | (u64::from(a.dmask) << 16) | (fmt_bits << 24));
    if !a.data.as_slice().is_empty() {
        a.data.as_slice().hash(&mut h);
    }
    if !wave {
        a.lanes.hash(&mut h);
    }
    std::mem::discriminant(&a.address).hash(&mut h);
    match &a.address {
        Address::Offset { index, offset, soffset, constant } => (index, offset, soffset, constant).hash(&mut h),
        Address::BufferSlot { slot, byte } => (slot, byte).hash(&mut h),
        Address::Pointer { address, offset, constant } => (address, offset, constant).hash(&mut h),
        Address::Lds { address, offsets } => (address, offsets).hash(&mut h),
        Address::None | Address::Image { .. } | Address::Ray(_) => {}
    }
    h.finish()
}

/// `probe` (a mergeable load's access, any `after`) reads what load `l` reads; a wave-level probe also ignores `lanes`.
fn same_load(m: &Module, probe: &MemAccess, ty: Ty, guard: Option<ExecMask>, wave: bool, l: ValueId) -> bool {
    let vl = &m.values[l.index()];
    if vl.ty != ty || vl.guard != guard {
        return false;
    }
    let Op::Mem(x) = &vl.op else {
        return false;
    };
    let MemAccess {
        after: _,
        op,
        space,
        descriptor,
        sampler,
        address,
        data,
        result,
        format,
        dmask,
        flags,
        lanes,
        guard: mem_guard,
        view,
    } = &**x;
    *op == probe.op
        && *space == probe.space
        && *descriptor == probe.descriptor
        && *sampler == probe.sampler
        && *result == probe.result
        && *format == probe.format
        && *dmask == probe.dmask
        && flags.identity() == probe.flags.identity()
        && (wave || *lanes == probe.lanes)
        && *mem_guard == probe.guard
        && *view == probe.view
        && *data == probe.data
        && *address == probe.address
}

#[inline]
fn resolve_guard(fwd: &Forward, guard: Option<ExecMask>) -> Option<ExecMask> {
    guard.map(|ExecMask(g)| ExecMask(fwd.get(g)))
}

/// `(block, position)` of every placed value, built only when a merge meets a guarded projection.
type DefLoc = OnceCell<Vec<(u32, u32)>>;

#[inline]
fn guard_dominates_def(m: &Module, dom: &Dominance, def_loc: &DefLoc, guard: Option<ExecMask>, target: ValueId) -> bool {
    let Some(ExecMask(g)) = guard else {
        return true;
    };
    let def_loc = def_loc.get_or_init(|| {
        let mut at = vec![NO_LOC; m.values.len()];
        for (bi, blk) in m.blocks.iter().enumerate() {
            for (pos, &vid) in blk.instructions.iter().enumerate() {
                at[vid.index()] = (bi as u32, pos as u32);
            }
        }
        at
    });
    let (gb, gp) = def_loc[g.index()];
    let (tb, tp) = def_loc[target.index()];
    if gb == u32::MAX || tb == u32::MAX {
        return false;
    }
    if gb == tb {
        gp < tp
    } else {
        dom.dominates(gb as usize, tb as usize)
    }
}

fn can_merge_loaded(
    m: &Module,
    dom: &Dominance,
    fwd: &Forward,
    loaded: &[u32],
    def_loc: &DefLoc,
    first: ValueId,
    id: ValueId,
) -> bool {
    let first_loaded = loaded[first.index()];
    let id_loaded = loaded[id.index()];
    if first_loaded == MULTI || id_loaded == MULTI {
        return false;
    }
    match (first_loaded != NIL, id_loaded != NIL) {
        (true, true) => {
            let keep = &m.values[first_loaded as usize];
            let drop = &m.values[id_loaded as usize];
            let keep_guard = resolve_guard(fwd, keep.guard);
            let drop_guard = resolve_guard(fwd, drop.guard);
            keep.ty == drop.ty
                && keep_guard == drop_guard
                && guard_dominates_def(m, dom, def_loc, keep_guard, first)
        }
        _ => true,
    }
}

const KIND_PURE: u8 = 0;
const KIND_LOAD: u8 = 1;
const KIND_DESC: u8 = 2;

type PhiArm = (usize, usize, ValueId);

fn phi_hash(ty: Ty, arms: &[(EdgeId, ValueId)], scratch: &mut Vec<PhiArm>) -> u64 {
    let mut h = Fx::default();
    ty.hash(&mut h);
    arms.len().hash(&mut h);
    match arms {
        [] => {}
        [(e0, a0)] => (e0.from.0, e0.successor, *a0).hash(&mut h),
        [(e0, a0), (e1, a1)] => {
            let x = (e0.from.0, e0.successor, *a0);
            let y = (e1.from.0, e1.successor, *a1);
            if x <= y {
                (x, y).hash(&mut h);
            } else {
                (y, x).hash(&mut h);
            }
        }
        _ => {
            scratch.clear();
            scratch.extend(arms.iter().map(|(e, a)| (e.from.0, e.successor, *a)));
            scratch.sort_unstable();
            scratch.as_slice().hash(&mut h);
        }
    }
    h.finish()
}

fn same_phi(
    m: &Module,
    ty: Ty,
    arms: &[(EdgeId, ValueId)],
    sorted_a: &[PhiArm],
    other: ValueId,
    scratch_b: &mut Vec<PhiArm>,
) -> bool {
    let vb = &m.values[other.index()];
    if vb.ty != ty {
        return false;
    }
    let Op::Phi(arms_b) = &vb.op else {
        return false;
    };
    if arms_b.len() != arms.len() {
        return false;
    }
    match (arms, arms_b.as_slice()) {
        ([], []) => true,
        ([(ea, va)], [(eb, vb)]) => (ea.from.0, ea.successor, *va) == (eb.from.0, eb.successor, *vb),
        ([(ea0, va0), (ea1, va1)], [(eb0, vb0), (eb1, vb1)]) => {
            let mut a = ((ea0.from.0, ea0.successor, *va0), (ea1.from.0, ea1.successor, *va1));
            if a.1 < a.0 {
                std::mem::swap(&mut a.0, &mut a.1);
            }
            let mut b = ((eb0.from.0, eb0.successor, *vb0), (eb1.from.0, eb1.successor, *vb1));
            if b.1 < b.0 {
                std::mem::swap(&mut b.0, &mut b.1);
            }
            a == b
        }
        _ => {
            scratch_b.clear();
            scratch_b.extend(arms_b.iter().map(|(e, a)| (e.from.0, e.successor, *a)));
            scratch_b.sort_unstable();
            sorted_a == scratch_b.as_slice()
        }
    }
}

#[derive(Clone, Copy)]
enum BlockPhis {
    None,
    One(ValueId),
    Many,
}

#[derive(Default)]
pub(super) struct GvnScratch {
    loaded: Vec<u32>,
    loaded_pairs: Vec<(u32, u32)>,
    loaded_touched: Vec<u32>,
    exit_versions: Vec<Versions>,
    dom_depth: Vec<u32>,
    load_meta: FxMap<ValueId, LoadMeta>,
    desc_meta: FxMap<ValueId, DescVn>,
    ro_desc_cache: FxMap<ValueId, Domain>,
    table: Table,
    dead: Vec<bool>,
    hoist: Vec<(ValueId, ValueId)>,
    stack: Vec<(usize, bool, usize)>,
    phi_map: FxMap<u64, ValueId>,
    phi_collisions: Vec<(u64, ValueId)>,
    phi_scratch_a: Vec<PhiArm>,
    phi_scratch_b: Vec<PhiArm>,
    unsettled: Vec<ValueId>,
}

pub(super) struct GvnResult {
    pub(super) dirty: Dirty,
    pub(super) compacted: bool,
    pub(super) rewrote_phi_arm: bool,
}

#[cfg(test)]
pub(super) fn run(m: &mut Module, tree: &Tree) -> Result<bool, V2Error> {
    let mut state = super::fold::SettleState::new();
    let res = run_with_state(m, tree, &mut state)?;
    Ok(res.compacted || !res.dirty.is_empty())
}

pub(super) fn run_with_state(
    m: &mut Module,
    tree: &Tree,
    state: &mut super::fold::SettleState,
) -> Result<GvnResult, V2Error> {
    let n = m.values.len();
    if n == 0 {
        return Ok(GvnResult { dirty: Dirty::NONE, compacted: false, rewrote_phi_arm: false });
    }
    let mut scratch = state.take_gvn_scratch();
    let track_settled = state.has_rule4_settled();
    let mut fwd = Forward::new(n);
    let mut has_load = false;
    scratch.loaded_pairs.clear();
    for (i, v) in m.values.iter().enumerate() {
        match &v.op {
            Op::Loaded(EffectId(e)) => scratch.loaded_pairs.push((e.0, i as u32)),
            Op::Mem(a) if !has_load => {
                if matches!(a.op, MemOp::Load | MemOp::Image(ImageOp::Load { .. }))
                    && a.space != MemSpace::Private
                    && !a.flags.glc
                    && !a.flags.dlc
                {
                    has_load = true;
                }
            }
            _ => {}
        }
    }
    let mem_ctx = if has_load {
        let writes = state.get_writes(m, tree);
        let joins = writes.joins(m, tree);
        let loops = &tree.pre_hoist_cfg(m).loops;
        let cyclic = tree.cyclic(m);
        Some((writes, joins, loops, cyclic))
    } else {
        None
    };
    if mem_ctx.is_some() {
        for e in scratch.loaded_touched.drain(..) {
            scratch.loaded[e as usize] = NIL;
        }
        if scratch.loaded.len() < n {
            scratch.loaded.resize(n, NIL);
        }
        for &(e, val) in &scratch.loaded_pairs {
            let slot = &mut scratch.loaded[e as usize];
            if *slot == NIL {
                *slot = val;
                scratch.loaded_touched.push(e);
            } else {
                *slot = MULTI;
            }
        }
        if scratch.exit_versions.len() < m.blocks.len() {
            scratch.exit_versions.resize(m.blocks.len(), Versions::ENTRY);
        }
        if scratch.dom_depth.len() < m.blocks.len() {
            scratch.dom_depth.resize(m.blocks.len(), 0);
        }
        if !scratch.load_meta.is_empty() {
            scratch.load_meta.clear();
        }
        if !scratch.ro_desc_cache.is_empty() {
            scratch.ro_desc_cache.clear();
        }
    }
    if !scratch.desc_meta.is_empty() {
        scratch.desc_meta.clear();
    }
    if !scratch.phi_map.is_empty() {
        scratch.phi_map.clear();
    }
    if !scratch.phi_collisions.is_empty() {
        scratch.phi_collisions.clear();
    }
    scratch.table.reset(n);
    scratch.hoist.clear();
    scratch.stack.clear();
    scratch.unsettled.clear();
    let def_loc = DefLoc::new();
    let mut any_dead = false;
    let mut dirty = Dirty::NONE;
    let mut rewrote_phi_arm = false;
    let entry = m.entry.0;
    if mem_ctx.is_some() {
        scratch.dom_depth[entry] = 0;
    }
    scratch.stack.push((entry, true, 0usize));
    while let Some((b, enter, mark)) = scratch.stack.pop() {
        if !enter {
            scratch.table.unwind(mark);
            continue;
        }
        let is_leaf = tree.children[b].is_empty();
        let scope_mark = scratch.table.scope.len();
        if !is_leaf {
            scratch.stack.push((b, false, scope_mark));
            let child_depth = if mem_ctx.is_some() { scratch.dom_depth[b] + 1 } else { 0 };
            for &c in tree.children[b].iter().rev() {
                if mem_ctx.is_some() {
                    scratch.dom_depth[c] = child_depth;
                }
                scratch.stack.push((c, true, 0));
            }
        }
        let mut block_phis = BlockPhis::None;
        let mut versions = match &mem_ctx {
            Some((_, joins, _, _)) => Versions::at_block(b, entry, tree.dom.idom(b), joins, &scratch.exit_versions),
            None => Versions::ENTRY,
        };
        let n_inst = m.blocks[b].instructions.len();
        for i in 0..n_inst {
            let id = m.blocks[b].instructions[i];
            if canonicalize(m, &fwd, id) {
                let v = &m.values[id.index()];
                dirty.set(value_dirty_domain(v));
                rewrote_phi_arm |= matches!(v.op, Op::Phi(_));
            }
            let can_insert = !is_leaf || i + 1 < n_inst;
            let v = &m.values[id.index()];
            if let Op::Phi(arms) = &v.op {
                if matches!(v.ty, Ty::Effect | Ty::Desc(_)) {
                    continue;
                }
                match block_phis {
                    BlockPhis::None => {
                        block_phis = BlockPhis::One(id);
                        continue;
                    }
                    BlockPhis::One(first) => {
                        let vf = &m.values[first.index()];
                        if let Op::Phi(first_arms) = &vf.op {
                            let fh = phi_hash(vf.ty, first_arms, &mut scratch.phi_scratch_a);
                            scratch.phi_map.insert(fh, first);
                        }
                        block_phis = BlockPhis::Many;
                    }
                    BlockPhis::Many => {}
                }
                let h = phi_hash(v.ty, arms, &mut scratch.phi_scratch_a);
                match scratch.phi_map.entry(h) {
                    std::collections::hash_map::Entry::Vacant(slot) => {
                        slot.insert(id);
                    }
                    std::collections::hash_map::Entry::Occupied(slot) => {
                        let twin = *slot.get();
                        if same_phi(m, v.ty, arms, &scratch.phi_scratch_a, twin, &mut scratch.phi_scratch_b) {
                            if fwd.set(id, twin) && track_settled {
                                scratch.unsettled.push(id);
                            }
                        } else if let Some(&(_, ctwin)) = scratch
                            .phi_collisions
                            .iter()
                            .find(|&&(ch, cid)| {
                                ch == h && same_phi(m, v.ty, arms, &scratch.phi_scratch_a, cid, &mut scratch.phi_scratch_b)
                            })
                        {
                            if fwd.set(id, ctwin) && track_settled {
                                scratch.unsettled.push(id);
                            }
                        } else {
                            scratch.phi_collisions.push((h, id));
                        }
                    }
                }
                continue;
            }
            if matches!(v.op, Op::Mem(_) | Op::Io(_) | Op::Host(_)) {
                let Some((writes, _, loops, cyclic)) = &mem_ctx else {
                    continue;
                };
                let traits = v.op.traits();
                if traits.effect.is_some() {
                    versions.advance(id, clobbers_with_traits(&v.op, traits));
                    if matches!(&v.op, Op::Io(io) if matches!(io.op, IoOp::Barrier { .. })) {
                        versions.advance_barrier(id);
                    }
                    if let Op::Mem(a) = &v.op
                        && mergeable_load_with_traits(a, traits)
                    {
                        let domain = writes.load_domain_cached(m, Some(&fwd), a, &mut scratch.ro_desc_cache);
                        let (at, wave) = (versions.get(domain), traits.wave_level);
                        let k = load_key(v.ty, v.guard, a, wave, domain, at);
                        let first = scratch.table.find(k, KIND_LOAD, |c| {
                            let Some(&meta) = scratch.load_meta.get(&c) else {
                                return false;
                            };
                            if meta.domain != domain || meta.version != at {
                                return false;
                            }
                            if domain == Domain::Immutable && meta.block != b {
                                let within_dom = scratch.dom_depth[b].saturating_sub(scratch.dom_depth[meta.block])
                                    <= MAX_IMMUTABLE_LOAD_DOM_DIST;
                                let same_loop = loops.inner[meta.block] == loops.inner[b]
                                    && loops.depth[meta.block] == loops.depth[b]
                                    && cyclic[meta.block] == cyclic[b];
                                if !within_dom || !same_loop || meta.barrier != versions.barrier {
                                    return false;
                                }
                            }
                            same_load(m, a, v.ty, v.guard, wave, c)
                                && can_merge_loaded(m, &tree.dom, &fwd, &scratch.loaded, &def_loc, c, id)
                        });
                        if let Some(first) = first {
                            let (after, claims) = (a.after.0, a.flags);
                            if let Op::Mem(kept) = &mut m.values[first.index()].op {
                                kept.flags.weaken(claims);
                            }
                            if !any_dead {
                                scratch.dead.clear();
                                scratch.dead.resize(n, false);
                                any_dead = true;
                            }
                            let first_loaded = scratch.loaded[first.index()];
                            let id_loaded = scratch.loaded[id.index()];
                            match (first_loaded != NIL, id_loaded != NIL) {
                                (true, true) => {
                                    let (keep, drop) = (ValueId(first_loaded), ValueId(id_loaded));
                                    fwd.set_strict(drop, keep);
                                    scratch.dead[drop.index()] = true;
                                    scratch.hoist.push((keep, first));
                                }
                                (false, true) => {
                                    let drop = ValueId(id_loaded);
                                    m.values[drop.index()].op = Op::Loaded(EffectId(first));
                                    scratch.loaded[first.index()] = drop.0;
                                    scratch.loaded_touched.push(first.0);
                                }
                                _ => {}
                            }
                            fwd.set_strict(id, after);
                            scratch.dead[id.index()] = true;
                            dirty.set(Dirty::LOADS);
                        } else if can_insert && scratch.loaded[id.index()] != MULTI {
                            scratch.load_meta.insert(
                                id,
                                LoadMeta { domain, version: at, block: b, barrier: versions.barrier },
                            );
                            scratch.table.insert(k, KIND_LOAD, id);
                        }
                    }
                }
                continue;
            }
            if let Op::Descriptor(src) = &v.op {
                let (ty, guard, d) = (v.ty, v.guard, desc_vn(m, Some(&fwd), src));
                let mut h = Fx::default();
                (ty, guard, d).hash(&mut h);
                let k = h.finish();
                let same = |c: ValueId| {
                    scratch.desc_meta.get(&c) == Some(&d)
                        && m.values[c.index()].ty == ty
                        && m.values[c.index()].guard == guard
                };
                match scratch.table.find(k, KIND_DESC, same) {
                    Some(c) => {
                        if fwd.set(id, c) && track_settled {
                            scratch.unsettled.push(id);
                        }
                    }
                    None if can_insert => {
                        scratch.desc_meta.insert(id, d);
                        scratch.table.insert(k, KIND_DESC, id);
                    }
                    None => {}
                }
                continue;
            }
            let Some(k) = key(v) else {
                continue;
            };
            let pure = |c: ValueId| same_value(m, c, id);
            match scratch.table.find(k, KIND_PURE, pure) {
                Some(c) => {
                    if fwd.set(id, c) && track_settled {
                        scratch.unsettled.push(id);
                    }
                }
                None if can_insert => {
                    scratch.table.insert(k, KIND_PURE, id);
                }
                None => {}
            }
        }
        if matches!(block_phis, BlockPhis::Many) {
            scratch.phi_map.clear();
            if !scratch.phi_collisions.is_empty() {
                scratch.phi_collisions.clear();
            }
        }
        if is_leaf {
            scratch.table.unwind(scope_mark);
        } else if mem_ctx.is_some() {
            scratch.exit_versions[b] = versions;
        }
    }
    let (fwd_dirty, fwd_phi) = fwd.apply_tracked_with_phi(m);
    dirty.set(fwd_dirty);
    rewrote_phi_arm |= fwd_phi;
    hoist_after(m, &scratch.hoist);
    let remove_res = if any_dead { super::remove(m, &scratch.dead) } else { Ok(false) };
    let compacted = match remove_res {
        Ok(c) => c,
        Err(e) => {
            state.put_gvn_scratch(scratch);
            return Err(e);
        }
    };
    if compacted || !dirty.is_empty() {
        state.note_dirty_with_seeds(m, dirty, compacted, &scratch.unsettled);
    }
    state.put_gvn_scratch(scratch);
    Ok(GvnResult { dirty, compacted, rewrote_phi_arm })
}

/// Move each kept `Loaded` projection right after its producer so it dominates every merged reader.
fn hoist_after(m: &mut Module, hoist: &[(ValueId, ValueId)]) {
    if hoist.is_empty() {
        return;
    }
    let mut after: FxMap<ValueId, Vec<ValueId>> = FxMap::default();
    let mut moved = vec![false; m.values.len()];
    for &(value, producer) in hoist {
        if !std::mem::replace(&mut moved[value.index()], true) {
            after.entry(producer).or_default().push(value);
        }
    }
    for b in &mut m.blocks {
        if !b.instructions.iter().any(|v| moved[v.index()] || after.contains_key(v)) {
            continue;
        }
        let mut next = Vec::with_capacity(b.instructions.len());
        for &v in &b.instructions {
            if moved[v.index()] {
                continue;
            }
            next.push(v);
            if let Some(list) = after.get(&v) {
                next.extend(list.iter().copied());
            }
        }
        b.instructions = next;
    }
}
