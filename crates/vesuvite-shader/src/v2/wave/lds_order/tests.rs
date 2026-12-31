use super::super::build::*;
use super::super::select;
use super::NativeLds;
use crate::v2::contracts::{V2Error, WaveLowering, WavePlan};
use crate::v2::ir::{
    Address, AtomicOp, EffectId, HostOp, HostScope, Input, IntOp, MaskOp, MemOp, Module, Op, Scalar, SysValue, Ty, ValueId, Width,
};
use crate::v2::wave::Wave;

fn int(b: &mut Build, block: usize, op: IntOp, xs: &[ValueId]) -> ValueId {
    b.value(block, Ty::U32, Op::Int(op, args(xs)))
}

fn bits(b: &mut Build, k: u64) -> ValueId {
    b.value(0, Ty::U32, Op::Bits(k))
}

/// The values a case builds its two accesses from: the lane, a wave-uniform input and the block they run in.
#[derive(Clone, Copy)]
struct Env {
    block: usize,
    lane: ValueId,
    /// `UserSgpr(0)`, or the loop counter when the case varies its base per visit.
    base: ValueId,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Run {
    Once,
    LoopFixedBase,
    LoopVaryingBase,
}

fn module(guest: Width, run: Run, accesses: impl FnOnce(&mut Build, Env)) -> Module {
    let mut b = Build::cs(guest, [guest.lanes(), 1, 1]);
    b.m.lds_bytes = 32768;
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    if run == Run::Once {
        accesses(&mut b, Env { block: 0, lane, base: user });
    } else {
        let (zero, one) = (bits(&mut b, 0), bits(&mut b, 1));
        let (body, exit) = (b.block(), b.block());
        b.jump(0, body);
        b.effect_phi(body);
        let i = b.phi(body, Ty::U32);
        accesses(&mut b, Env { block: body, lane, base: if run == Run::LoopVaryingBase { i } else { user } });
        let next = int(&mut b, body, IntOp::Add, &[i, one]);
        let more = b.value(body, Ty::BOOL, cmp_lt(next, user));
        b.branch(body, more, body, exit);
        b.set_phi(i, vec![(edge_id(0, 0), zero), (edge_id(body, 0), next)]);
        b.effect_phi(exit);
        b.close_effect_phis();
    }
    b.m.verify().unwrap();
    b.m
}

fn plan(m: &Module) -> NativeLds {
    let host = caps(m.guest, true);
    select(m, &options(host)).unwrap().native_lds
}

fn store2(after: EffectId, address: ValueId, data: ValueId, offsets: [u16; 2]) -> Op {
    let Op::Mem(mut a) = lds_store(after, address, data) else { unreachable!() };
    a.address = Address::Lds { address, offsets };
    Op::Mem(a)
}

fn atomic(after: EffectId, address: ValueId, data: ValueId, op: AtomicOp, returns: bool) -> Op {
    let Op::Mem(mut a) = lds_atomic_add(after, address, data) else { unreachable!() };
    a.op = MemOp::Atomic { op, returns };
    a.result = returns.then_some(Ty::U32);
    Op::Mem(a)
}

#[test]
fn only_one_unobserved_commutative_op_lets_two_atomics_run_unfenced() {
    use AtomicOp::*;
    let cases = [
        ((Add, false), (Add, false), true),
        ((UMax, false), (UMax, false), true),
        ((Xor, false), (Xor, false), true),
        ((Add, false), (UMax, false), false),
        ((SMin, false), (UMin, false), false),
        ((And, false), (Or, false), false),
        ((Add, true), (Add, false), false),
        ((Add, false), (Add, true), false),
        ((Swap, false), (Swap, false), false),
        ((Inc, false), (Inc, false), false),
    ];
    for guest in [Width::W32, Width::W64] {
        for (first, then, free) in cases {
            let m = module(guest, Run::Once, |b, e| {
                let at = bits(b, 0);
                for (op, returns) in [first, then] {
                    b.effect(e.block, |after| atomic(after, at, e.lane, op, returns));
                }
            });
            assert_eq!(plan(&m).fences.is_empty(), free, "{guest:?} {first:?} then {then:?}");
        }
    }
}

#[test]
fn commuting_atomics_stay_fenced_from_the_load_that_reads_them() {
    let mut load = ValueId(0);
    let m = module(Width::W32, Run::Once, |b, e| {
        let at = bits(b, 0);
        for _ in 0..2 {
            b.effect(e.block, |after| atomic(after, at, e.lane, AtomicOp::Add, false));
        }
        load = b.effect(e.block, |after| lds_load(after, at));
        let got = b.value(e.block, Ty::U32, Op::Loaded(EffectId(load)));
        b.effect(e.block, |after| export(after, got));
    });
    assert_eq!(plan(&m).fences, [load]);
}

/// An address as IR over `(lane, base)` and as the bytes it denotes.
type Shape = (&'static str, fn(&mut Build, Env) -> ValueId, fn(u32, u32) -> u32);

fn scaled(b: &mut Build, e: Env, lane: ValueId, shift: u64, op: IntOp) -> ValueId {
    let (two, shift) = (bits(b, 2), bits(b, shift));
    let lanes = int(b, e.block, IntOp::Shl, &[lane, two]);
    let base = int(b, e.block, IntOp::Shl, &[e.base, shift]);
    int(b, e.block, op, &[lanes, base])
}

fn flipped(b: &mut Build, e: Env) -> ValueId {
    let one = bits(b, 1);
    int(b, e.block, IntOp::Xor, &[e.lane, one])
}

const SHAPES: [Shape; 9] = [
    ("4l", |b, e| { let k = bits(b, 4); int(b, e.block, IntOp::Mul, &[e.lane, k]) }, |l, _| 4 * l),
    ("8l", |b, e| { let k = bits(b, 8); int(b, e.block, IntOp::Mul, &[e.lane, k]) }, |l, _| 8 * l),
    ("4(l^1)", |b, e| { let (x, k) = (flipped(b, e), bits(b, 4)); int(b, e.block, IntOp::Mul, &[x, k]) }, |l, _| 4 * (l ^ 1)),
    ("4l+64u", |b, e| scaled(b, e, e.lane, 6, IntOp::Add), |l, u| (4 * l).wrapping_add(u.wrapping_mul(64))),
    ("4l+128u", |b, e| scaled(b, e, e.lane, 7, IntOp::Add), |l, u| (4 * l).wrapping_add(u.wrapping_mul(128))),
    ("4l-64u", |b, e| scaled(b, e, e.lane, 6, IntOp::Sub), |l, u| (4 * l).wrapping_sub(u.wrapping_mul(64))),
    ("4(l^1)+64u", |b, e| { let x = flipped(b, e); scaled(b, e, x, 6, IntOp::Add) }, |l, u| (4 * (l ^ 1)).wrapping_add(u.wrapping_mul(64))),
    ("4l+64u+64u", |b, e| {
        let six = bits(b, 6);
        let at = scaled(b, e, e.lane, 6, IntOp::Add);
        let base = int(b, e.block, IntOp::Shl, &[e.base, six]);
        int(b, e.block, IntOp::Add, &[at, base])
    }, |l, u| (4 * l).wrapping_add(u.wrapping_mul(128))),
    ("4l+u", |b, e| scaled(b, e, e.lane, 0, IntOp::Add), |l, u| (4 * l).wrapping_add(u)),
];

/// Some two distinct lanes of one wave touch a common dword through `f` and `g` on visits the case allows.
fn lanes_meet(guest: Width, run: Run, f: fn(u32, u32) -> u32, g: fn(u32, u32) -> u32) -> bool {
    let bases = [0u32, 1, 2, 3, 5, 8];
    let visits = bases.iter().flat_map(|&u| bases.iter().map(move |&v| (u, v)));
    let mut allowed = visits.filter(|&(u, v)| run == Run::LoopVaryingBase || u == v);
    allowed.any(|(u, v)| (0..guest.lanes()).any(|i| (0..guest.lanes()).any(|j| i != j && f(i, u) >> 2 == g(j, v) >> 2)))
}

#[test]
fn an_unfenced_store_and_load_never_meet_in_two_lanes() {
    let mut unfenced = Vec::new();
    for guest in [Width::W32, Width::W64] {
        for run in [Run::Once, Run::LoopFixedBase, Run::LoopVaryingBase] {
            for (first, build_first, f) in SHAPES {
                for (then, build_then, g) in SHAPES {
                    let m = module(guest, run, |b, e| {
                        let (at, from) = (build_first(b, e), build_then(b, e));
                        b.effect(e.block, |after| lds_store(after, at, e.lane));
                        let load = b.effect(e.block, |after| lds_load(after, from));
                        let got = b.value(e.block, Ty::U32, Op::Loaded(EffectId(load)));
                        b.effect(e.block, |after| export(after, got));
                    });
                    if plan(&m).fences.is_empty() {
                        assert!(!lanes_meet(guest, run, f, g), "{guest:?} {run:?}: {first} then {then} lost its fence");
                        unfenced.push((run, first, then));
                    }
                }
            }
        }
    }
    // Address pairs only the exact per-lane evaluation keeps apart: `^` is no affine key.
    for run in [Run::Once, Run::LoopFixedBase] {
        for same in ["4(l^1)", "4(l^1)+64u"] {
            assert!(unfenced.contains(&(run, same, same)), "{run:?}: {same} is one lane's own bytes");
        }
    }
    assert!(!unfenced.contains(&(Run::Once, "4l+64u", "4l+128u")), "one uniform at two scales is two bases");
}

/// Two `ds_write2` pairs at `(unknown lane value << 4) + base * 4`, at byte offsets `first` and `then`.
fn striped(guest: Width, run: Run, first: [u16; 2], then: [u16; 2]) -> Module {
    module(guest, run, |b, e| {
        let (two, four) = (bits(b, 2), bits(b, 4));
        let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
        let row = int(b, e.block, IntOp::MulHi { signed: false }, &[e.lane, user]);
        let row = int(b, e.block, IntOp::Shl, &[row, four]);
        let base = int(b, e.block, IntOp::Shl, &[e.base, two]);
        let at = int(b, e.block, IntOp::Add, &[row, base]);
        let data = b.value(e.block, Ty::V(Scalar::U32, 2), Op::Compose(vec![e.lane, e.base]));
        for offsets in [first, then] {
            b.effect(e.block, |after| store2(after, at, data, offsets));
        }
    })
}

#[test]
fn stores_on_distinct_residues_need_no_fence_unless_their_base_moves() {
    for guest in [Width::W32, Width::W64] {
        for run in [Run::Once, Run::LoopFixedBase] {
            assert!(plan(&striped(guest, run, [8, 12], [0, 4])).fences.is_empty(), "{guest:?} {run:?}");
            assert!(!plan(&striped(guest, run, [4, 8], [0, 4])).fences.is_empty(), "{guest:?} {run:?}: dword 4 is shared");
        }
        let moved = plan(&striped(guest, Run::LoopVaryingBase, [8, 12], [0, 4]));
        assert!(!moved.fences.is_empty(), "{guest:?}: the next visit's base shifts one store onto the other's dwords");
    }
}

#[test]
fn a_stationary_handoff_between_lanes_keeps_its_fence() {
    for guest in [Width::W32, Width::W64] {
        let mut load = ValueId(0);
        let m = module(guest, Run::Once, |b, e| {
            let own = SHAPES[0].1(b, e);
            let across = SHAPES[2].1(b, e);
            b.effect(e.block, |after| lds_store(after, own, e.lane));
            load = b.effect(e.block, |after| lds_load(after, across));
            let got = b.value(e.block, Ty::U32, Op::Loaded(EffectId(load)));
            b.effect(e.block, |after| export(after, got));
        });
        assert_eq!(plan(&m).fences, [load], "{guest:?}");
    }
}

/// `mbcnt` of every lane: the subgroup lane id, a builtin of its own on a `Native` host.
fn subgroup_lane(b: &mut Build) -> ValueId {
    let zero = bits(b, 0);
    let all = b.value(0, Ty::Mask, Op::Bits(if b.m.guest == Width::W64 { u64::MAX } else { u64::from(u32::MAX) }));
    let low = b.value(0, Ty::U32, Op::Mask(MaskOp::Mbcnt { high: false }, args(&[all, zero])));
    match b.m.guest {
        Width::W32 => low,
        Width::W64 => b.value(0, Ty::U32, Op::Mask(MaskOp::Mbcnt { high: true }, args(&[all, low]))),
    }
}

#[test]
fn a_pair_keeps_its_fence_when_it_mixes_local_ids_with_subgroup_lane_ids() {
    for guest in [Width::W32, Width::W64] {
        for (store_by_lane, load_by_lane) in [(false, false), (true, true), (false, true), (true, false)] {
            for flip in [false, true] {
                let m = module(guest, Run::Once, |b, e| {
                    let lane = subgroup_lane(b);
                    let mut at = |by_lane: bool| {
                        let env = Env { lane: if by_lane { lane } else { e.lane }, ..e };
                        SHAPES[if flip { 2 } else { 0 }].1(b, env)
                    };
                    let (to, from) = (at(store_by_lane), at(load_by_lane));
                    b.effect(e.block, |after| lds_store(after, to, e.lane));
                    let load = b.effect(e.block, |after| lds_load(after, from));
                    let got = b.value(e.block, Ty::U32, Op::Loaded(EffectId(load)));
                    b.effect(e.block, |after| export(after, got));
                });
                let unmixed = store_by_lane == load_by_lane;
                assert_eq!(plan(&m).fences.is_empty(), unmixed, "{guest:?} store={store_by_lane} load={load_by_lane} flip={flip}");
            }
        }
    }
}

/// `lds[4 * lane] = lane; out = lds[4 * (lane ^ 1)]`, sealed with one `Native` fence.
fn sealed_handoff(guest: Width) -> WavePlan {
    let m = module(guest, Run::Once, |b, e| {
        let (own, across) = (SHAPES[0].1(b, e), SHAPES[2].1(b, e));
        b.effect(e.block, |after| lds_store(after, own, e.lane));
        let load = b.effect(e.block, |after| lds_load(after, across));
        let got = b.value(e.block, Ty::U32, Op::Loaded(EffectId(load)));
        let past = bits(b, 4 * u64::from(guest.lanes()));
        let out = int(b, e.block, IntOp::Add, &[own, past]);
        b.effect(e.block, |after| lds_store(after, out, got));
    });
    WavePlan::seal(Wave.lower(m, options(caps(guest, true))).unwrap())
}

#[derive(Clone, Copy, Debug)]
enum Damage {
    Removed,
    Widened,
    Weakened,
    MovedPastTheLoad,
}

#[test]
fn sealing_refuses_a_native_fence_that_no_longer_orders_its_access() {
    for guest in [Width::W32, Width::W64] {
        let placed = sealed_handoff(guest).route().native_lds.placed.clone();
        let [(Some(site), barrier)] = placed[..] else { panic!("{guest:?}: one fence before a live load, got {placed:?}") };
        sealed_handoff(guest).rewrite_host_for_test(|_| {}).unwrap_or_else(|e| panic!("{guest:?}: untouched: {e:?}"));
        for damage in [Damage::Removed, Damage::Widened, Damage::Weakened, Damage::MovedPastTheLoad] {
            let refused = sealed_handoff(guest).rewrite_host_for_test(|h| {
                let m = &mut h.module;
                let prior = m.values[barrier.index()].op.traits().effect.unwrap();
                let rethread = |m: &mut Module, v: ValueId, to: EffectId| match &mut m.values[v.index()].op {
                    Op::Mem(a) => a.after = to,
                    Op::Host(HostOp::WorkgroupBarrier { after, .. }) => *after = to,
                    op => panic!("{op:?} is on no effect chain"),
                };
                let next = m.values.iter().position(|v| v.op.traits().effect == Some(EffectId(site)) && v.ty == Ty::Effect);
                let next = ValueId(next.expect("the last store follows the load") as u32);
                match damage {
                    Damage::Removed => {
                        rethread(m, site, prior);
                        let slot = &mut m.values[barrier.index()];
                        (slot.ty, slot.op) = (Ty::U32, Op::Bits(0));
                    }
                    Damage::Widened | Damage::Weakened => {
                        let Op::Host(HostOp::WorkgroupBarrier { scope, semantics, .. }) = &mut m.values[barrier.index()].op else { unreachable!() };
                        match damage {
                            Damage::Widened => *scope = HostScope::Workgroup,
                            _ => *semantics |= 0x40,
                        }
                    }
                    Damage::MovedPastTheLoad => {
                        rethread(m, site, prior);
                        rethread(m, barrier, EffectId(site));
                        rethread(m, next, EffectId(barrier));
                    }
                }
                for b in &mut m.blocks {
                    if matches!(damage, Damage::MovedPastTheLoad) && let Some(i) = b.instructions.iter().position(|&v| v == barrier) {
                        b.instructions.remove(i);
                        let after_site = b.instructions.iter().position(|&v| v == site).unwrap() + 1;
                        b.instructions.insert(after_site, barrier);
                    }
                }
            });
            let r = match refused {
                Err(V2Error::Refused(r)) => r,
                Err(e) => panic!("{guest:?} {damage:?}: {e:?}"),
                Ok(_) => panic!("{guest:?} {damage:?}: sealing accepted the damage"),
            };
            assert_eq!(r.obligation, "planned native LDS fence lost", "{guest:?} {damage:?}");
        }
    }
}
