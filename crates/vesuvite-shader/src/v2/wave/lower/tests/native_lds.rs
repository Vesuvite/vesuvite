use super::*;
use super::workgroup_oracle::run_workgroup;
use std::collections::BTreeMap;
use crate::v2::contracts::Convergence;
use crate::v2::wave::{NativeLds, RouteRefusal, select};

const STAGE: u32 = 1 << (HwStage::Cs as u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Second {
    Read,
    Atomic,
}

/// `lds[lane] = lane`, then a read or returning add at `lds[(lane + shift) % wave]` whose result goes to `lds[wave + lane]`.
fn handoff(guest: Width, second: Second, shift: u32, guest_barrier: bool) -> (Module, ValueId, ValueId) {
    let n = guest.lanes();
    let mut b = Build::cs(guest, [n, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let own = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    let other = if shift == 0 {
        own
    } else {
        let step = b.value(0, Ty::U32, Op::Bits(u64::from(shift)));
        let wrap = b.value(0, Ty::U32, Op::Bits(u64::from(n - 1)));
        let next = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lane, step])));
        let next = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[next, wrap])));
        b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[next, two])))
    };
    let first = b.effect(0, |after| lds_store(after, own, lane));
    if guest_barrier {
        b.effect(0, barrier);
    }
    let then = b.effect(0, |after| match second {
        Second::Read => lds_load(after, other),
        Second::Atomic => lds_atomic_add(after, other, lane),
    });
    let got = b.value(0, Ty::U32, Op::Loaded(EffectId(then)));
    let past = b.value(0, Ty::U32, Op::Bits(u64::from(4 * n)));
    let out = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[own, past])));
    b.effect(0, |after| lds_store(after, out, got));
    b.m.lds_bytes = 8 * n;
    b.m.verify().unwrap();
    (b.m, first, then)
}

/// Every way a compute guest runs `Native`: at the host's default width, and pinned away from it.
fn native_targets() -> [(Width, TargetCaps); 4] {
    let pinned64 = TargetCaps { pin64_stages: STAGE, ..caps(Width::W32, true) };
    [
        (Width::W32, caps(Width::W32, true)),
        (Width::W32, caps(Width::W64, true)),
        (Width::W64, caps(Width::W64, true)),
        (Width::W64, pinned64),
    ]
}

fn is_subgroup_fence(op: &Op) -> bool {
    matches!(op, Op::Host(HostOp::WorkgroupBarrier { slot: None, scope: HostScope::Subgroup, .. }))
}

fn after(m: &Module, id: ValueId) -> ValueId {
    m.values[id.index()].op.traits().effect.expect("effect op").0
}

#[test]
fn native_route_fences_a_cross_lane_lds_handoff_and_certifies() {
    for (guest, target) in native_targets() {
        for second in [Second::Read, Second::Atomic] {
            let name = format!("{guest:?} on {:?} {second:?}", target.default_width);
            let (m, first, then) = handoff(guest, second, 1, false);
            let route = select(&m, &options(target)).unwrap();
            assert_eq!((route.model, route.convergence), (WaveModel::Native(guest), Convergence::Maximal), "{name}");
            assert_eq!(route.native_lds.fences, [then], "{name}");

            let plan = WavePlan::seal(Wave.lower(m, options(target)).unwrap_or_else(|e| panic!("{name}: {e:?}")));
            let host = relower(&plan);
            let fence = after(&host.module, then);
            assert!(is_subgroup_fence(&host.module.values[fence.index()].op), "{name}: the fence precedes the access");
            assert_eq!(after(&host.module, fence), first, "{name}: and follows the store");

            let sealed = plan.module();
            let &[site] = plan.route().native_lds.fences.as_slice() else { panic!("{name}: one sealed fence") };
            assert!(is_subgroup_fence(&sealed.values[after(sealed, site).index()].op), "{name}: rekeyed with its access");
            encode_and_validate(&plan, &name);
        }
    }
}

#[test]
fn native_fence_pins_the_default_width_only_when_needed() {
    let target = caps(Width::W32, true);
    let pin = |shift| select(&handoff(Width::W32, Second::Read, shift, false).0, &options(target)).unwrap().pin;
    assert_eq!(pin(1), Some(Width::W32), "a subgroup fence needs full subgroups");
    assert_eq!(pin(0), None);
}

#[test]
fn guest_barrier_or_lane_private_lds_needs_no_native_fence() {
    for (guest, target) in native_targets() {
        for (shift, guest_barrier) in [(1, true), (0, false)] {
            let name = format!("{guest:?} shift={shift} barrier={guest_barrier}");
            let (m, ..) = handoff(guest, Second::Read, shift, guest_barrier);
            let route = select(&m, &options(target)).unwrap();
            assert_eq!((route.model, route.convergence), (WaveModel::Native(guest), Convergence::Independent), "{name}");
            assert_eq!(route.native_lds, NativeLds::default(), "{name}");
            let plan = WavePlan::seal(Wave.lower(m, options(target)).unwrap());
            assert!(!plan.module().values.iter().any(|v| is_subgroup_fence(&v.op)), "{name}");
            encode_and_validate(&plan, &name);
        }
    }
}

#[test]
fn module_without_lds_writes_plans_no_native_order() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let load = b.effect(0, |after| lds_load(after, zero));
    b.value(0, Ty::U32, Op::Loaded(EffectId(load)));
    b.m.lds_bytes = 4;
    b.m.verify().unwrap();
    assert!(!NativeLds::needed(&b.m));
    let route = select(&b.m, &options(caps(Width::W32, true))).unwrap();
    assert_eq!((route.convergence, route.native_lds), (Convergence::Independent, NativeLds::default()));
}

#[test]
fn native_fence_takes_subgroup_uniform_control_flow_or_refuses() {
    let mut target = caps(Width::W32, false);
    let module = |shift| handoff(Width::W32, Second::Read, shift, false).0;
    assert_eq!(obligation(select(&module(1), &options(target))), "in-wave LDS order needs a reconvergence mode");
    assert!(select(&module(0), &options(target)).is_ok(), "nothing to order");
    target.subgroup_uniform_cf = true;
    let plan = WavePlan::seal(Wave.lower(module(1), options(target)).unwrap());
    assert_eq!(plan.execution().convergence, Convergence::SubgroupUniform);
    plan.check_emission(&Emitter.encode(&plan).unwrap()).unwrap();
}

#[test]
fn requested_native_route_recomputes_its_fences_and_must_converge() {
    let opts = options(caps(Width::W32, true));
    let (m, _, then) = handoff(Width::W32, Second::Read, 1, false);
    let request = || select(&m, &opts).unwrap().request();
    let plan = WavePlan::seal(CertifiedRoute::certify(clone_module(&m), opts, request()).unwrap());
    assert_eq!(plan.guest_route().native_lds.fences, [then]);
    let mut independent = request();
    independent.convergence = Convergence::Independent;
    let refused = CertifiedRoute::certify(clone_module(&m), opts, independent);
    assert_eq!(obligation(refused), "in-wave LDS order convergence proof missing");
}

/// Every lane stores or adds at `lds[0]`; the add's result goes to `lds[1 + lane]`.
fn same_address(guest: Width, atomic: bool) -> (Module, ValueId) {
    let n = guest.lanes();
    let mut b = Build::cs(guest, [n, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let access = b.effect(0, |after| if atomic { lds_atomic_add(after, zero, lane) } else { lds_store(after, zero, lane) });
    if atomic {
        let old = b.value(0, Ty::U32, Op::Loaded(EffectId(access)));
        let [two, four] = [2, 4].map(|c| b.value(0, Ty::U32, Op::Bits(c)));
        let slot = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
        let out = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[slot, four])));
        b.effect(0, |after| lds_store(after, out, old));
    }
    b.m.lds_bytes = 4 + 4 * n;
    b.m.verify().unwrap();
    (b.m, access)
}

#[test]
fn native_route_records_same_access_collisions_without_refusing() {
    for (guest, target) in native_targets() {
        for maximal in [true, false] {
            let target = TargetCaps { profile: caps(guest, maximal).profile, ..target };
            let (m, store) = same_address(guest, false);
            let route = select(&m, &options(target)).unwrap();
            assert_eq!(route.model, WaveModel::Native(guest));
            assert_eq!(route.native_lds, NativeLds { fences: Vec::new(), unordered: vec![store], ..Default::default() });
            assert_eq!(route.convergence, Convergence::Independent);
        }
    }
}

#[test]
fn wide_route_fallback_keeps_the_first_refusal() {
    let exchange_refusal = "split halves cannot keep lane order within one LDS access";
    let (m, add) = same_address(Width::W64, true);
    let expected = RouteRefusal { offset: Some(m.values[add.index()].offset), obligation: exchange_refusal };
    let route = select(&m, &options(caps(Width::W32, true))).unwrap();
    assert_eq!((route.model, route.refused_first), (WaveModel::LanePairs, Some(expected)));
    let plan = WavePlan::seal(Wave.lower(clone_module(&m), options(caps(Width::W32, true))).unwrap());
    assert_eq!(plan.route().refused_first, Some(expected), "certification carries it");
    assert_eq!(select(&m, &paired(caps(Width::W32, true))).unwrap().refused_first, None, "pairs were tried first");
    assert_eq!(obligation(select(&m, &options(caps(Width::W32, false)))), exchange_refusal, "both refuse: the exchange's");

    let (m, ..) = handoff(Width::W64, Second::Read, 1, false);
    let route = select(&m, &paired(caps(Width::W32, false))).unwrap();
    assert_eq!(route.model, WaveModel::SplitExchange);
    assert_eq!(route.refused_first.map(|r| r.obligation), Some("lane pairs require maximal reconvergence"));
}

/// The console runs a wave's lanes in step, so its compiler leaves out the barrier between a store and a read of another lane's cell when one wave is the whole group.
#[test]
fn every_route_orders_a_private_store_against_another_lanes_access() {
    let w32 = caps(Width::W32, true);
    let routes = [
        ("native", Width::W32, options(w32), WaveModel::Native(Width::W32)),
        ("split", Width::W64, options(w32), WaveModel::SplitExchange),
        ("lane pairs", Width::W64, paired(w32), WaveModel::LanePairs),
    ];
    for (name, guest, o, model) in routes {
        let n = guest.lanes();
        // The other lane sits in this lane's own half, in the other one, or in the same host invocation.
        for shift in [1, 33, 32].into_iter().filter(|s| s % n != 0) {
            let other = |l: u32| (l + shift) % n;
            let own = || 0..n;
            let cases = [
                ("read", handoff(guest, Second::Read, shift, false).0, own().chain(own().map(other)).collect::<Vec<_>>()),
                ("atomic", handoff(guest, Second::Atomic, shift, false).0, own().map(|c| c + (c + n - shift % n) % n).chain(own().map(other)).collect()),
                ("overwrite", overwrite(guest, shift), own().chain(own().map(|l| 1000 + other(l))).collect()),
            ];
            // The split refuses a returning LDS atomic, so lane pairs take that one.
            for (second, m, want) in cases.into_iter().filter(|c| c.0 != "atomic" || model != WaveModel::SplitExchange) {
                let label = format!("{name} {second} shift {shift}");
                let mut o = o;
                o.disable_opt = true;
                let plan = WavePlan::seal(Wave.lower(m, o).unwrap());
                assert_eq!(plan.model(), model, "{label}");
                encode_and_validate(&plan, &label);
                let before: Vec<u32> = own().map(|l| 1000 + l).collect();
                let holds = |host: &HostModule, seed| {
                    let ran = run_workgroup(host, seed, &before, &BTreeMap::new());
                    ran.lds == want && ran.races == 0
                };
                let host = relower(&plan);
                assert!((0..16).all(|seed| holds(&host, seed)), "{label}");
                // One invocation runs lanes `l` and `l + 32` in program order, so pairs need no fence between those two.
                let needed = !(model == WaveModel::LanePairs && shift == 32);
                let bare = without_fences(&plan);
                assert_eq!((0..16).any(|seed| !holds(&bare, seed)), needed, "{label}: the oracle sees a missing fence");
            }
        }
    }
}

/// `r = lds[(lane + shift) % wave]; lds[lane] = lane; lds[wave + lane] = r`: the store must not reach the other lane's earlier read.
fn overwrite(guest: Width, shift: u32) -> Module {
    let n = guest.lanes();
    let mut b = Build::cs(guest, [n, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let [two, step, wrap, past] = [2, shift, n - 1, 4 * n].map(|c| b.value(0, Ty::U32, Op::Bits(u64::from(c))));
    let own = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    let next = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lane, step])));
    let next = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[next, wrap])));
    let other = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[next, two])));
    let read = b.effect(0, |after| lds_load(after, other));
    let got = b.value(0, Ty::U32, Op::Loaded(EffectId(read)));
    b.effect(0, |after| lds_store(after, own, lane));
    let out = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[own, past])));
    b.effect(0, |after| lds_store(after, out, got));
    b.m.lds_bytes = 8 * n;
    b.m.verify().unwrap();
    b.m
}

/// `plan`'s host with every fence the lowering placed made to order nothing.
fn without_fences(plan: &WavePlan) -> HostModule {
    let mut host = relower(plan);
    let fences: Vec<usize> = (0..host.module.values.len())
        .filter(|&i| matches!(host.module.values[i].op, Op::Host(HostOp::WorkgroupBarrier { .. })))
        .collect();
    assert!(!fences.is_empty(), "the route placed a fence");
    for block in &mut host.module.blocks {
        block.instructions.retain(|v| !fences.contains(&v.index()));
    }
    host
}
