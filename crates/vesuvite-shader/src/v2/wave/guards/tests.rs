//! Tests and shared CFG builders for route-specific dead-edge guard proofs.
mod dispatches;
mod routing;
mod stale;
mod units;

use super::*;
use crate::ResourceType;
use crate::v2::wave::build::*;

pub(super) fn desc() -> Ty {
    Ty::Desc(DescKind::Buffer)
}

/// `0: if cond -> 2 else 1; 1: d = root; -> 2; 2: phi(0.0 Pending, 1.0 d); access(phi)`.
pub(in crate::v2) fn shape(
    size: u32,
    condition: impl FnOnce(&mut Build) -> ValueId,
    lanes: impl FnOnce(&mut Build) -> ValueId,
    scalar: bool,
) -> (Module, ValueId) {
    let mut b = Build::cs(Width::W64, [size, 1, 1]);
    let cond = condition(&mut b);
    let lanes = lanes(&mut b);
    let bound = b.block();
    let join = b.block();
    b.branch(0, cond, join, bound);
    b.effect_phi(bound);
    let d = b.value(
        bound,
        desc(),
        Op::Descriptor(ResourceProvenance::Root {
            slot: 0,
            kind: ResourceType::Srv,
        }),
    );
    b.jump(bound, join);
    b.effect_phi(join);
    let phi = b.phi(join, desc());
    b.m.values[phi.index()].op = Op::DescriptorPhi(vec![
        (edge_id(0, 0), DescriptorArm::Pending("unbound table entry")),
        (edge_id(bound, 0), DescriptorArm::Bound(d)),
    ]);
    let zero = b.value(join, Ty::U32, Op::Bits(0));
    b.effect(join, |after| buffer_load(after, phi, zero, lanes, scalar));
    b.close_effect_phis();
    b.m.verify().unwrap();
    (b.m, phi)
}

pub(in crate::v2) fn exec(_: &mut Build) -> ValueId {
    ValueId(0)
}

/// How the structurizer's dispatch flag treats the pending arm's path.
#[derive(Clone, Copy, PartialEq)]
pub(in crate::v2) enum Flag {
    /// Set to 1 on the pending path only: the wave branches past the reader.
    Skips,
    /// 0 on both paths: the reader runs on the pending path.
    Reads,
    /// Lane-data dependent: nothing is known.
    Unknown,
}

/// `0: if user -> 1 else 2; 1: d = root -> 3; 2: -> 3 (pending);`
/// `3: p = phi(1 d, 2 pending), f = phi(1 0, 2 flag) [, q = phi(3 p) in 4]; if f -> 6 else 5; 5: load(p or q); 6: return`.
pub(in crate::v2) fn dispatch(flag: Flag, nested: bool, read_before_branch: bool) -> (Module, ValueId) {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let zero32 = b.value(0, Ty::U32, Op::Bits(0));
    let cond = b.value(0, Ty::BOOL, cmp_lt(zero32, user));
    let (off, on) = (
        b.value(0, Ty::BOOL, Op::Bits(0)),
        b.value(0, Ty::BOOL, Op::Bits(1)),
    );
    let pending_flag = match flag {
        Flag::Skips => on,
        Flag::Reads => off,
        Flag::Unknown => cond,
    };
    let bound = b.block();
    let pending = b.block();
    let join = b.block();
    b.branch(0, cond, bound, pending);
    b.effect_phi(bound);
    let d = b.value(
        bound,
        desc(),
        Op::Descriptor(ResourceProvenance::Root {
            slot: 0,
            kind: ResourceType::Srv,
        }),
    );
    b.jump(bound, join);
    b.effect_phi(pending);
    b.jump(pending, join);
    b.effect_phi(join);
    let phi = b.phi(join, desc());
    b.m.values[phi.index()].op = Op::DescriptorPhi(vec![
        (edge_id(bound, 0), DescriptorArm::Bound(d)),
        (edge_id(pending, 0), DescriptorArm::Pending("unbound table entry")),
    ]);
    let f = b.phi(join, Ty::BOOL);
    b.set_phi(f, vec![(edge_id(bound, 0), off), (edge_id(pending, 0), pending_flag)]);
    let zero = b.value(join, Ty::U32, Op::Bits(0));
    if read_before_branch {
        b.effect(join, |after| buffer_load(after, phi, zero, ValueId(0), false));
    }
    let (head, read) = if nested {
        let mid = b.block();
        b.jump(join, mid);
        b.effect_phi(mid);
        let q = b.phi(mid, desc());
        b.m.values[q.index()].op = Op::DescriptorPhi(vec![(edge_id(join, 0), DescriptorArm::Bound(phi))]);
        let g = b.phi(mid, Ty::BOOL);
        b.set_phi(g, vec![(edge_id(join, 0), f)]);
        (mid, (q, g))
    } else {
        (join, (phi, f))
    };
    let reader = b.block();
    let exit = b.block();
    b.branch(head, read.1, exit, reader);
    b.effect_phi(reader);
    b.effect(reader, |after| buffer_load(after, read.0, zero, ValueId(0), false));
    b.jump(reader, exit);
    b.effect_phi(exit);
    b.close_effect_phis();
    b.m.verify().unwrap();
    (b.m, phi)
}

pub(super) fn root(slot: u8) -> Op {
    Op::Descriptor(ResourceProvenance::Root {
        slot,
        kind: ResourceType::Srv,
    })
}

/// A lane-data condition evaluated in `at`.
pub(super) fn unknown(b: &mut Build, at: usize, sgpr: u8) -> ValueId {
    let user = b.value(at, Ty::U32, Op::Input(Input::UserSgpr(sgpr)));
    let zero = b.value(at, Ty::U32, Op::Bits(0));
    b.value(at, Ty::BOOL, cmp_lt(zero, user))
}

/// `0: if user -> 1 else 2; 1: d = root -> 3; 2: -> 3 (pending); 3: p = phi(1 d, 2 pending), f = phi(1 bound, 2 pending)`.
/// Returns the builder, `p`, `f` and the join.
pub(super) fn flagged(ty: Ty, bound: u64, pending: u64) -> (Build, ValueId, ValueId, usize) {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let cond = unknown(&mut b, 0, 0);
    let (on_bound, on_pending) = (b.value(0, ty, Op::Bits(bound)), b.value(0, ty, Op::Bits(pending)));
    let [bnd, pnd, join] = [(); 3].map(|_| b.block());
    for x in [bnd, pnd, join] {
        b.effect_phi(x);
    }
    b.branch(0, cond, bnd, pnd);
    let d = b.value(bnd, desc(), root(0));
    b.jump(bnd, join);
    b.jump(pnd, join);
    let p = b.phi(join, desc());
    b.m.values[p.index()].op = Op::DescriptorPhi(vec![
        (edge_id(bnd, 0), DescriptorArm::Bound(d)),
        (edge_id(pnd, 0), DescriptorArm::Pending("unbound table entry")),
    ]);
    let f = b.phi(join, ty);
    b.set_phi(f, vec![(edge_id(bnd, 0), on_bound), (edge_id(pnd, 0), on_pending)]);
    (b, p, f, join)
}

pub(super) fn proven(m: &Module, p: ValueId) -> bool {
    let found = witnesses(m);
    let pending = Witness::DeadAccess { phi: p, edge: edge_id(2, 0) };
    assert!(found.iter().all(|w| verify(m, *w)), "{found:?}");
    assert!(found.iter().all(|w| *w == pending), "{found:?}");
    found == [pending]
}

/// How the last leaf of a one-hot dispatch sets its flags.
#[derive(Clone, Copy, PartialEq)]
pub(in crate::v2) enum Leaf {
    OneHot,
    Zero,
    Opaque,
}

/// `from: if c_1 -> L_1 else .. if c_{k-1} -> L_{k-1} else L_k; L_i -> M: g_j = phi(L_i: i == j)`; returns `M` and the `g_j`.
pub(super) fn one_hot_chain(b: &mut Build, mut from: usize, k: usize, last: Leaf) -> (usize, Vec<ValueId>) {
    let mut leaves = Vec::new();
    for i in 0..k - 1 {
        let c = unknown(b, from, (i % 15 + 1) as u8);
        let [leaf, next] = [(); 2].map(|_| b.block());
        for x in [leaf, next] {
            b.effect_phi(x);
        }
        b.branch(from, c, leaf, next);
        leaves.push(leaf);
        from = next;
    }
    leaves.push(from);
    let merge = b.block();
    b.effect_phi(merge);
    let mut arms = vec![Vec::new(); k];
    for (i, &leaf) in leaves.iter().enumerate() {
        b.jump(leaf, merge);
        for (j, a) in arms.iter_mut().enumerate() {
            let v = match last {
                Leaf::Zero if i == k - 1 => b.value(leaf, Ty::BOOL, Op::Bits(0)),
                Leaf::Opaque if i == k - 1 && j == i => unknown(b, leaf, 1),
                _ => b.value(leaf, Ty::BOOL, Op::Bits(u64::from(i == j))),
            };
            a.push((edge_id(leaf, 0), v));
        }
    }
    let flags = arms
        .into_iter()
        .map(|a| {
            let g = b.phi(merge, Ty::BOOL);
            b.set_phi(g, a);
            g
        })
        .collect();
    (merge, flags)
}

/// `from: if g_1 -> to else .. if g_k -> to else R`; returns `R`.
pub(super) fn past_flags(b: &mut Build, mut from: usize, flags: &[ValueId], to: usize) -> usize {
    for &g in flags {
        let next = b.block();
        b.effect_phi(next);
        b.branch(from, g, to, next);
        from = next;
    }
    from
}

/// `flagged`, then a `k`-leaf one-hot dispatch at its join, then `if g_1 -> exit else .. if g_k -> exit else R: load(p)`.
/// Returns the module, `p` and `R`.
pub(in crate::v2) fn one_hot_dispatch(k: usize, last: Leaf) -> (Module, ValueId, usize) {
    let (mut b, p, _, join) = flagged(Ty::BOOL, 0, 1);
    let (merge, flags) = one_hot_chain(&mut b, join, k, last);
    let exit = b.block();
    b.effect_phi(exit);
    let reader = past_flags(&mut b, merge, &flags, exit);
    let zero = b.value(reader, Ty::U32, Op::Bits(0));
    b.effect(reader, |after| buffer_load(after, p, zero, ValueId(0), false));
    b.jump(reader, exit);
    b.close_effect_phis();
    b.m.verify().unwrap();
    (b.m, p, reader)
}

/// `0: if (u || u') -> B else D; B: h = phi(0 !u), if h -> P else A; A: a -> P; P: f = phi(A a, B h) -> J; D: d = root -> J;`
/// `J: p = phi(D d, P pending), F = phi(P f, D 0), if F -> exit else R: load(p)`. Returns the module, `p`, `R` and `P -> J`.
pub(in crate::v2) fn flag_set_before_the_arm(a: Leaf) -> (Module, ValueId, usize, EdgeId) {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let u = unknown(&mut b, 0, 0);
    let opaque = unknown(&mut b, 0, 1);
    let [arm_a, arm_b, pend, bnd, join, reader, exit] = [(); 7].map(|_| b.block());
    for x in [arm_a, arm_b, pend, bnd, join, reader, exit] {
        b.effect_phi(x);
    }
    let on = b.value(0, Ty::BOOL, Op::Bits(1));
    let off = b.value(0, Ty::BOOL, Op::Bits(0));
    let pending = b.value(0, Ty::BOOL, Op::Select { condition: u, yes: on, no: opaque });
    let not_u = b.value(0, Ty::BOOL, Op::Select { condition: u, yes: off, no: on });
    b.branch(0, pending, arm_b, bnd);
    let a = match a {
        Leaf::OneHot => b.value(arm_a, Ty::BOOL, Op::Bits(1)),
        Leaf::Zero => b.value(arm_a, Ty::BOOL, Op::Bits(0)),
        Leaf::Opaque => unknown(&mut b, arm_a, 2),
    };
    b.jump(arm_a, pend);
    let h = b.phi(arm_b, Ty::BOOL);
    b.set_phi(h, vec![(edge_id(0, 0), not_u)]);
    b.branch(arm_b, h, pend, arm_a);
    let f = b.phi(pend, Ty::BOOL);
    b.set_phi(f, vec![(edge_id(arm_a, 0), a), (edge_id(arm_b, 0), h)]);
    b.jump(pend, join);
    let d = b.value(bnd, desc(), root(0));
    let zero = b.value(bnd, Ty::BOOL, Op::Bits(0));
    b.jump(bnd, join);
    let arm = edge_id(pend, 0);
    let p = b.phi(join, desc());
    b.m.values[p.index()].op =
        Op::DescriptorPhi(vec![(edge_id(bnd, 0), DescriptorArm::Bound(d)), (arm, DescriptorArm::Pending("unbound table entry"))]);
    let flag = b.phi(join, Ty::BOOL);
    b.set_phi(flag, vec![(arm, f), (edge_id(bnd, 0), zero)]);
    b.branch(join, flag, exit, reader);
    let off = b.value(reader, Ty::U32, Op::Bits(0));
    b.effect(reader, |after| buffer_load(after, p, off, ValueId(0), false));
    b.jump(reader, exit);
    b.close_effect_phis();
    b.m.verify().unwrap();
    (b.m, p, reader, arm)
}

/// `n` empty blocks chained after `from`; returns the last.
pub(super) fn chain(b: &mut Build, mut from: usize, n: usize) -> usize {
    for _ in 0..n {
        let next = b.block();
        b.effect_phi(next);
        b.jump(from, next);
        from = next;
    }
    from
}

/// `route`'s flow for `phi` over `edge`, and how many blocks it ran.
pub(super) fn routed_visits(m: &Module, phi: ValueId, edge: EdgeId) -> (bool, usize) {
    let place = Placement::of(m);
    let session = RouteSession::new(m, &place);
    let cx = &session.cx;
    let join = m.blocks[edge.from.0].terminator.edges().nth(edge.successor).unwrap().to.0;
    let flow = Flow::new(cx, Some((phi, edge)), None, Rc::new(Paths(vec![arrival(m, &place, &cx.scope, edge)])));
    let ok = flow.cross(&State::default(), edge).is_some_and(|s| flow.unobserved_from(join, s));
    assert_eq!(ok, session.route(phi, edge).is_ok());
    (ok, flow.visited.get())
}
