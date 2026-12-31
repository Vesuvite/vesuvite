//! E: SSA optimization; every rewrite goes through `Module::for_each_use_mut`.
mod dce;
mod demand_mask;
pub(in crate::v2) mod fold;
mod forward;
mod gvn;
mod mem2reg;
pub(in crate::v2) mod pipeline;
pub(in crate::v2) mod post;
mod pre_hoist;
#[cfg(test)]
pub(super) mod testkit;
#[cfg(test)]
mod tests;
mod users;
mod verify;
mod waterfall;

pub(in crate::v2) use fold::{compare, implies_in, lane_reads, quad_reads};
pub(super) use forward::{Consts, Forward, Tree, cyclic_blocks, nth_succ, provenance_site, remove, remove_mapped};
pub(in crate::v2) use users::Placement;
pub(super) use users::{Users, UsersScratch};

use super::contracts::{IrPass, V2Error};
use super::ir::{DescriptorArm, FxMap, FxSet, MemSpace, Module, Op, Ty, Value, ValueId, Width};
use super::pass::PassRunner;
use super::wave::guards::RouteSession;
use std::cell::OnceCell;

/// Per-pass dirty-domain bitmask tracking which IR domains mutated since a pass last converged.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Dirty(u8);

impl Dirty {
    pub(super) const NONE: Self = Self(0);
    pub(super) const MASKS: Self = Self(1 << 0);
    pub(super) const SELECTS: Self = Self(1 << 1);
    pub(super) const LOADS: Self = Self(1 << 2);
    pub(super) const PURE: Self = Self(1 << 3);
    pub(super) const CFG: Self = Self(1 << 4);
    pub(super) const PRIVATE: Self = Self(1 << 5);
    pub(super) const WRITES: Self = Self(1 << 6);
    pub(super) const ALL: Self = Self(0x7F);

    #[inline]
    pub(super) const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub(super) const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    #[inline]
    pub(super) const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub(super) fn set(&mut self, other: Self) {
        self.0 |= other.0;
    }
}

/// Dirty domains affected when value `v` itself or one of its operands mutates.
pub(super) fn value_dirty_domain(v: &Value) -> Dirty {
    let mut d = Dirty::PURE;
    if v.ty == Ty::Mask || v.ty == Ty::BOOL || matches!(v.op, Op::Mask(..)) {
        d.set(Dirty::MASKS);
    }
    if v.ty == Ty::BOOL || matches!(v.op, Op::Select { .. }) {
        d.set(Dirty::SELECTS);
    }
    match &v.op {
        Op::Mem(a) => {
            if a.space == MemSpace::Private {
                d.set(Dirty::PRIVATE);
            }
            if v.op.traits().volatile {
                if a.space == MemSpace::Image {
                    d.set(Dirty::WRITES);
                }
            } else {
                d.set(Dirty::LOADS);
            }
        }
        Op::Io(_) | Op::Host(_) | Op::Descriptor(_) | Op::DescriptorPhi(_) | Op::Loaded(_) | Op::Extract { .. } => {
            d.set(Dirty::LOADS);
        }
        _ => {}
    }
    d
}

/// Per-pass pending dirty domains across `rounds_tracked` and `settle_with_tree`.
#[derive(Clone, Copy, Debug)]
struct PassDirty {
    mem2reg: Dirty,
    fold: Dirty,
    gvn: Dirty,
    pre_hoist: Dirty,
    demand_mask: Dirty,
    split_loads: Dirty,
    dce: Dirty,
}

impl PassDirty {
    fn from(d: Dirty) -> Self {
        Self {
            mem2reg: d,
            fold: d,
            gvn: d,
            pre_hoist: d,
            demand_mask: d,
            split_loads: d,
            dce: d,
        }
    }

    fn all() -> Self {
        Self::from(Dirty::ALL)
    }

    fn mark_all(&mut self, d: Dirty) {
        if d.is_empty() {
            return;
        }
        self.mem2reg.set(d);
        self.fold.set(d);
        self.gvn.set(d);
        self.pre_hoist.set(d);
        self.demand_mask.set(d);
        self.split_loads.set(d);
        self.dce.set(d);
    }
}

/// Dead-code elimination alone: the one clean-up that also holds where threads branch on their own.
pub(super) fn sweep_dead(m: &mut Module) -> Result<bool, V2Error> {
    dce::run_with_state(m, &mut fold::SettleState::new())
}

pub struct Optimize {
    /// Run the optional transforms too (EXEC-zero skip elision).
    pub optional: bool,
}

impl Optimize {
    pub(super) fn run_observed<O: super::driver::Observer>(
        &self,
        module: &mut Module,
        shader_hash: u64,
        obs: &mut O,
    ) -> Result<(), V2Error> {
        let mut runner = PassRunner::new(obs, shader_hash, module.stage);
        pipeline::run_observed(module, self.optional, &mut runner)
    }
}

impl IrPass for Optimize {
    fn run(&self, module: &mut Module) -> Result<(), V2Error> {
        self.run_observed(module, 0, &mut ())
    }
}

/// Local rounds to a fixpoint, then Rule 4 select elision over the cleaned module, repeated only while it rewrites.
#[cfg(test)]
fn settle(
    module: &mut Module,
    facts: &mut verify::Facts,
    budget: &mut pre_hoist::Budget,
    state: &mut fold::SettleState,
) -> Result<Tree, V2Error> {
    let mut obs = ();
    let mut runner = PassRunner::new(&mut obs, 0, module.stage);
    pipeline::settle_observed(module, facts, budget, state, &mut runner)
}

#[cfg(test)]
fn settle_with_tree(
    module: &mut Module,
    facts: &mut verify::Facts,
    budget: &mut pre_hoist::Budget,
    tree: Tree,
    state: &mut fold::SettleState,
    pass_dirty: PassDirty,
    check_empty_masks: bool,
) -> Result<Tree, V2Error> {
    let mut obs = ();
    let mut runner = PassRunner::new(&mut obs, 0, module.stage);
    pipeline::settle_with_tree_observed(
        module,
        facts,
        budget,
        tree,
        state,
        pass_dirty,
        check_empty_masks,
        &mut runner,
    )
}

/// Whether `m` has a private access for `mem2reg`; no pass inside `settle` creates one.
fn has_private(m: &Module) -> bool {
    m.values.iter().any(|v| matches!(&v.op, Op::Mem(a) if a.space == MemSpace::Private))
}

/// `mem2reg (while private) → fold → gvn → pre_hoist → demand_mask → split_scalar_loads → dce` until none changes.
#[cfg(test)]
fn rounds_tracked(
    module: &mut Module,
    facts: &mut verify::Facts,
    budget: &mut pre_hoist::Budget,
    tree: &Tree,
    private: &mut bool,
    state: &mut fold::SettleState,
    pass_dirty: &mut PassDirty,
) -> Result<Dirty, V2Error> {
    let mut obs = ();
    let mut runner = PassRunner::new(&mut obs, 0, module.stage);
    pipeline::rounds_tracked_observed(module, facts, budget, tree, private, state, pass_dirty, &mut runner)
}

/// A refused or Rule 12 stale data-phi arm, or a refused select operand, whose value every wave path routes away
/// from every reader becomes an unread zero.
fn discharge_refused_arms(m: &mut Module, state: &mut fold::SettleState) -> bool {
    // Every refused arm or operand, and every stale root, starts from a Rule 12 seed.
    if !m.values.iter().any(|v| fold::stale_seed(m, &v.op)) {
        return false;
    }
    let users = state.take_users(m);
    let (dead, selects) = {
        let (place, route) = (OnceCell::new(), OnceCell::new());
        refused_unread(m, &users, &place, &route)
    };
    state.put_users(users);
    let changed = unread_arms(m, dead);
    unread_operands(m, selects) || changed
}

/// The one route session over `m`, built on first use from its placement.
fn session<'a>(m: &'a Module, place: &'a OnceCell<Placement>, session: &'a OnceCell<RouteSession<'a>>) -> &'a RouteSession<'a> {
    session.get_or_init(|| RouteSession::new(m, place.get_or_init(|| Placement::of(m))))
}

/// The refused or stale data-phi arms and refused select operands `discharge_refused_arms` rewrites, all proven over one session.
fn refused_unread<'a>(
    m: &'a Module,
    users: &Users,
    place: &'a OnceCell<Placement>,
    route: &'a OnceCell<RouteSession<'a>>,
) -> (Vec<(ValueId, usize)>, Vec<(ValueId, ValueId)>) {
    let mut dead = Vec::new();
    let stale: FxSet<ValueId> = fold::stale_roots(m, users).into_iter().collect();
    for (i, v) in m.values.iter().enumerate() {
        let Op::Phi(arms) = &v.op else {
            continue;
        };
        let phi = ValueId(i as u32);
        for (k, &(edge, a)) in arms.iter().enumerate() {
            // A phi arm becomes a zero, which only data has; any other refused arm stays refused.
            if !(matches!(m.values[a.index()].op, Op::Refused(_)) || stale.contains(&a)) || !v.ty.is_data() {
                continue;
            }
            if session(m, place, route).routed_away(phi, edge) {
                dead.push((phi, k));
            }
        }
    }
    (dead, refused_select_operands(m, users, || session(m, place, route)))
}

/// Selects nested deeper than this under a descriptor arm are not searched for refused leaves.
const REFUSED_ARM_DEPTH: usize = 16;

/// A `Bound` descriptor arm whose value is refused on every select path carries no descriptor: it becomes `Pending`
/// with the first refusal, which Bind discharges if unread or refuses with that same reason; returns whether any changed.
fn pend_refused_descriptor_arms(m: &mut Module) -> bool {
    if !m.values.iter().any(|v| matches!(v.op, Op::Refused(_))) {
        return false;
    }
    let mut pend = Vec::new();
    for (i, v) in m.values.iter().enumerate() {
        let Op::DescriptorPhi(arms) = &v.op else {
            continue;
        };
        for (k, (_, arm)) in arms.iter().enumerate() {
            if let DescriptorArm::Bound(x) = arm
                && let Some(why) = refused_only(m, *x, REFUSED_ARM_DEPTH)
            {
                pend.push((i, k, why));
            }
        }
    }
    for &(i, k, why) in &pend {
        if let Op::DescriptorPhi(arms) = &mut m.values[i].op {
            arms[k].1 = DescriptorArm::Pending(why);
        }
    }
    !pend.is_empty()
}

/// The refusal of `x` when every leaf of its select tree (within `depth`) is `Refused`.
fn refused_only(m: &Module, x: ValueId, depth: usize) -> Option<&'static str> {
    match &m.values.get(x.index())?.op {
        Op::Refused(why) => Some(why),
        Op::Select { yes, no, .. } if depth > 0 => {
            let why = refused_only(m, *yes, depth - 1)?;
            refused_only(m, *no, depth - 1).map(|_| why)
        }
        _ => None,
    }
}

/// Each `(select, x)` of a refused carrier `x` every select reading which is proven never to use it on any wave path.
fn refused_select_operands<'a>(m: &Module, users: &Users, route: impl Fn() -> &'a RouteSession<'a>) -> Vec<(ValueId, ValueId)> {
    let pairs = refused_selects_in(m, users);
    let mut unread: FxMap<ValueId, bool> = FxMap::default();
    for &(sel, x) in &pairs {
        let ok = unread.entry(x).or_insert(true);
        *ok = *ok && route().unread_value(x, sel);
    }
    pairs.into_iter().filter(|(_, x)| unread[x]).collect()
}

/// Each `(select, x)` where `x` is `Refused`, or a `Compose`/`Bitcast` with a `Refused` operand, and every reader of `x`
/// is a select reading it only as an arm: the candidates Rule 4 tries to discharge, all of one `x` together.
pub(in crate::v2) fn refused_selects(m: &Module) -> Vec<(ValueId, ValueId)> {
    refused_selects_in(m, &Users::of(m))
}

fn refused_selects_in(m: &Module, users: &Users) -> Vec<(ValueId, ValueId)> {
    let refused = |x: ValueId| matches!(m.values[x.index()].op, Op::Refused(_));
    let carrier = |x: ValueId| match &m.values[x.index()].op {
        Op::Refused(_) => true,
        Op::Compose(parts) => parts.iter().any(|&p| refused(p)),
        Op::Bitcast(a) => refused(*a),
        _ => false,
    };
    let mut out = Vec::new();
    for (x, readers) in users.iter() {
        if readers.is_empty() || users.control[x.index()] || !carrier(x) {
            continue;
        }
        let arm_of = |sel: ValueId| {
            let v = &m.values[sel.index()];
            matches!(v.op, Op::Select { condition, yes, no } if condition != x && yes != no && v.guard.is_none_or(|g| g.0 != x))
        };
        if readers.iter().all(|&sel| arm_of(sel)) {
            out.extend(readers.iter().map(|&sel| (sel, x)));
        }
    }
    out
}

/// Point each select's proven-unread operand at its other operand, which any type has; returns whether any changed.
fn unread_operands(m: &mut Module, dead: Vec<(ValueId, ValueId)>) -> bool {
    let mut changed = false;
    for (sel, r) in dead {
        if let Op::Select { yes, no, .. } = &mut m.values[sel.index()].op {
            let live = if *yes == r { *no } else { *yes };
            for x in [yes, no] {
                if *x == r {
                    *x = live;
                    changed = true;
                }
            }
        }
    }
    changed
}

/// Point each proven-unread phi arm `(phi, k)` at an interned zero; returns whether any changed.
pub(super) fn unread_arms(m: &mut Module, dead: Vec<(ValueId, usize)>) -> bool {
    if dead.is_empty() {
        return false;
    }
    let mut consts = Consts::of(m);
    for (phi, k) in dead {
        let zero = consts.get(m, m.values[phi.index()].ty, 0);
        if let Op::Phi(arms) = &mut m.values[phi.index()].op {
            arms[k].1 = zero;
        }
    }
    consts.place(m);
    true
}

/// All-lanes mask bits at guest width.
pub(in crate::v2) fn ones(guest: Width) -> u64 {
    match guest {
        Width::W32 => u64::from(u32::MAX),
        Width::W64 => u64::MAX,
    }
}

/// Append a value to the arena; the caller places it in a block.
pub(super) fn push(m: &mut Module, offset: usize, ty: Ty, op: Op) -> ValueId {
    let id = ValueId(m.values.len() as u32);
    m.values.push(Value {
        offset,
        ty,
        op,
        guard: None,
    });
    id
}
