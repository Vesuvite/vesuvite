use super::super::{HostModule, clone_module, lower};
use crate::ResourceType;
use crate::v2::contracts::{SpirvEmitter, V2Error, WaveLowering, WaveModel, WavePlan};
use crate::v2::emit_spirv::Emitter;
use crate::v2::ir::{
    AtomicOp, DescKind, EffectId, FxSet, HostOp, HostScope, IntOp, MemOp, MemSpace, Module, Op,
    ResourceProvenance, SysValue, Ty, ValueId, Width,
};
use crate::v2::wave::Wave;
use crate::v2::wave::build::*;

/// `lds[lane * 4] = lane; old = rmw(lds[key * 4], lane); buf[lane * 4] = lds[(lane ^ 1) * 4] + old`, `key` being `lane & 3` when `varying`, else the group id.
fn store_atomic_load(op: AtomicOp, varying: bool) -> Module {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let buffer = ResourceProvenance::Root { slot: 1, kind: ResourceType::Uav };
    let buffer = b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(buffer));
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let three = b.value(0, Ty::U32, Op::Bits(3));
    let own = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    let neighbour = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[lane, one])));
    let across = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[neighbour, two])));
    let key = match varying {
        true => Op::Int(IntOp::And, args(&[lane, three])),
        false => Op::Sys(SysValue::WorkgroupId(0)),
    };
    let key = b.value(0, Ty::U32, key);
    let address = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[key, two])));
    b.effect(0, |after| lds_store(after, own, lane));
    let rmw = b.effect(0, |after| {
        let Op::Mem(mut a) = lds_atomic_add(after, address, lane) else { unreachable!() };
        a.op = MemOp::Atomic { op, returns: true };
        Op::Mem(a)
    });
    let old = b.value(0, Ty::U32, Op::Loaded(EffectId(rmw)));
    let load = b.effect(0, |after| lds_load(after, across));
    let seen = b.value(0, Ty::U32, Op::Loaded(EffectId(load)));
    let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[seen, old])));
    b.effect(0, |after| {
        let Op::Mem(mut a) = buffer_load(after, buffer, own, ValueId(0), false) else { unreachable!() };
        a.op = MemOp::Store;
        a.data = args(&[sum]);
        a.result = None;
        Op::Mem(a)
    });
    b.m.lds_bytes = 1024;
    b.m.verify().unwrap();
    b.m
}

fn sealed_pairs(m: Module) -> WavePlan {
    let mut target = caps(Width::W32, true);
    target.zero_init_workgroup_memory = true;
    let plan = WavePlan::seal(Wave.lower(on_records(m), paired(target)).unwrap());
    assert_eq!(plan.model(), WaveModel::LanePairs);
    assert!(plan.host().lowered_serial_stores.is_empty(), "only the atomic brings handoff barriers");
    plan
}

fn relowered(plan: &WavePlan) -> HostModule {
    lower(clone_module(plan.guest()), plan.guest_execution(), plan.guest_route()).unwrap()
}

/// Effects ordered before `from`; with `fenced`, only those no subgroup barrier separates from it.
fn effects_before(m: &Module, from: ValueId, fenced: bool) -> FxSet<ValueId> {
    let prior = |v: ValueId| -> Vec<ValueId> {
        match &m.values[v.index()].op {
            Op::Phi(arms) => arms.iter().map(|&(_, arm)| arm).collect(),
            op => op.traits().effect.map(|e| e.0).into_iter().collect(),
        }
    };
    let mut seen = FxSet::default();
    let mut work = prior(from);
    while let Some(v) = work.pop() {
        let handoff = matches!(m.values[v.index()].op, Op::Host(HostOp::WorkgroupBarrier { scope: HostScope::Subgroup, .. }));
        if seen.insert(v) && !(fenced && handoff) {
            work.extend(prior(v));
        }
    }
    seen
}

fn lds_accesses(m: &Module, want: impl Fn(&MemOp) -> bool) -> Vec<ValueId> {
    let placed = m.blocks.iter().flat_map(|b| b.instructions.iter().copied());
    placed
        .filter(|v| matches!(&m.values[v.index()].op, Op::Mem(a) if a.space == MemSpace::Lds && want(&a.op)))
        .collect()
}

fn assert_atomic_fenced(m: &Module, name: &str) {
    let stores = lds_accesses(m, |op| *op == MemOp::Store);
    let atomics = lds_accesses(m, |op| matches!(op, MemOp::Atomic { .. }));
    let loads = lds_accesses(m, |op| *op == MemOp::Load);
    for (then, first, what) in [(&atomics, &stores, "store before atomic"), (&loads, &atomics, "atomic before load")] {
        assert!(!then.is_empty() && !first.is_empty(), "{name}: {what} is present");
        for &t in then {
            let (all, open) = (effects_before(m, t, false), effects_before(m, t, true));
            for f in first {
                assert!(all.contains(f), "{name}: {what} stays ordered");
                assert!(!open.contains(f), "{name}: {what} needs a subgroup barrier on every path");
            }
        }
    }
}

fn assert_plan_fenced(plan: &WavePlan, name: &str) {
    let host = relowered(plan);
    host.verify().unwrap_or_else(|e| panic!("{name}: {e:?}"));
    assert_atomic_fenced(&host.module, &format!("{name} lowered"));
    plan.host().verify().unwrap_or_else(|e| panic!("{name}: {e:?}"));
    assert_atomic_fenced(&plan.host().module, &format!("{name} optimized"));
    let out = Emitter.encode(plan).unwrap_or_else(|e| panic!("{name}: {e:?}"));
    plan.check_emission(&out).unwrap_or_else(|e| panic!("{name}: {e:?}"));
    if crate::spirv_val::is_available_for("vulkan1.3") {
        plan.emit(&Emitter).unwrap_or_else(|e| panic!("{name}: {e:?}"));
    }
}

#[test]
fn coalesced_add_is_fenced_from_the_store_before_it_and_the_load_after_it() {
    for varying in [false, true] {
        let plan = sealed_pairs(store_atomic_load(AtomicOp::Add, varying));
        assert_eq!(plan.guest_route().pairs.as_ref().unwrap().coalesced.len(), 1, "varying={varying}");
        assert_plan_fenced(&plan, &format!("add varying={varying}"));
    }
}

#[test]
fn serial_atomic_is_fenced_from_the_store_before_it_and_the_load_after_it() {
    for op in [AtomicOp::Xor, AtomicOp::Swap] {
        for varying in [false, true] {
            let plan = sealed_pairs(store_atomic_load(op, varying));
            assert_eq!(plan.host().lowered_serial_atomics.len(), 1, "{op:?} varying={varying}");
            assert_plan_fenced(&plan, &format!("{op:?} varying={varying}"));
        }
    }
}

/// Two returning atomics on `lds[(lane & 3) * 4]`, with an LDS load of that dword between them when `load`, whose results all reach a buffer.
fn atomic_chain(first: AtomicOp, then: AtomicOp, load: bool) -> Module {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let buffer = ResourceProvenance::Root { slot: 1, kind: ResourceType::Uav };
    let buffer = b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(buffer));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let three = b.value(0, Ty::U32, Op::Bits(3));
    let own = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    let key = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[lane, three])));
    let address = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[key, two])));
    let mut seen = Vec::new();
    for op in [Some(first), None, Some(then)] {
        let effect = match op {
            Some(op) => b.effect(0, |after| {
                let Op::Mem(mut a) = lds_atomic_add(after, address, lane) else { unreachable!() };
                a.op = MemOp::Atomic { op, returns: true };
                Op::Mem(a)
            }),
            None if load => b.effect(0, |after| lds_load(after, address)),
            None => continue,
        };
        seen.push(b.value(0, Ty::U32, Op::Loaded(EffectId(effect))));
    }
    let sum = seen.into_iter().reduce(|x, y| b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[x, y])))).unwrap();
    b.effect(0, |after| {
        let Op::Mem(mut a) = buffer_load(after, buffer, own, ValueId(0), false) else { unreachable!() };
        a.op = MemOp::Store;
        a.data = args(&[sum]);
        a.result = None;
        Op::Mem(a)
    });
    b.m.lds_bytes = 1024;
    b.m.verify().unwrap();
    b.m
}

/// Every LDS atomic stays separated by a handoff barrier from each LDS access ordered before or after it.
fn assert_chain_fenced(m: &Module, name: &str) {
    let accesses = lds_accesses(m, |_| true);
    let atomics = lds_accesses(m, |op| matches!(op, MemOp::Atomic { .. }));
    let mut ordered = 0;
    for &then in &accesses {
        let (all, open) = (effects_before(m, then, false), effects_before(m, then, true));
        for first in accesses.iter().filter(|&&f| f != then && all.contains(&f) && (atomics.contains(&f) || atomics.contains(&then))) {
            ordered += 1;
            assert!(!open.contains(first), "{name}: {first:?} reaches {then:?} without a handoff barrier");
        }
    }
    assert!(ordered > 0, "{name}: the accesses are chained");
}

#[test]
fn back_to_back_atomics_share_one_handoff_barrier_and_a_load_between_them_needs_two() {
    for (first, then) in [(AtomicOp::Xor, AtomicOp::Swap), (AtomicOp::Swap, AtomicOp::Xor)] {
        for load in [false, true] {
            let name = format!("{first:?} {then:?} load={load}");
            let plan = sealed_pairs(atomic_chain(first, then, load));
            let host = relowered(&plan);
            host.verify().unwrap_or_else(|e| panic!("{name}: {e:?}"));
            let [a, b] = host.lowered_serial_atomics.as_slice() else { panic!("{name}: two serial atomics") };
            assert_eq!(a.exit_barrier == b.entry_barrier, !load, "{name}");
            assert_chain_fenced(&host.module, &format!("{name} lowered"));
            assert_chain_fenced(&plan.host().module, &format!("{name} optimized"));
            let out = Emitter.encode(&plan).unwrap_or_else(|e| panic!("{name}: {e:?}"));
            plan.check_emission(&out).unwrap_or_else(|e| panic!("{name}: {e:?}"));
            if crate::spirv_val::is_available_for("vulkan1.3") {
                plan.emit(&Emitter).unwrap_or_else(|e| panic!("{name}: {e:?}"));
            }
        }
    }
}

#[test]
fn host_verify_rejects_dropping_a_shared_handoff_barrier() {
    let plan = sealed_pairs(atomic_chain(AtomicOp::Xor, AtomicOp::Swap, false));
    let mut host = relowered(&plan);
    let shared = host.lowered_serial_atomics[1].entry_barrier;
    assert_eq!(shared, host.lowered_serial_atomics[0].exit_barrier);
    for b in &mut host.module.blocks {
        b.instructions.retain(|&v| v != shared);
    }
    let Err(V2Error::Refused(r)) = host.verify_host_only() else { panic!("a missing handoff barrier must refuse") };
    assert_eq!(r.obligation, "lowered serial atomic missing subgroup handoff barrier");
}

/// Moves the effect `v` from its place to just after `to`, rethreading both effect chains.
fn move_effect_after(m: &mut Module, v: ValueId, to: ValueId) {
    let rethread = |op: &mut Op, after: EffectId| match op {
        Op::Mem(a) => a.after = after,
        Op::Io(io) => io.after = after,
        Op::Host(HostOp::WorkgroupBarrier { after: a, .. }) => *a = after,
        op => panic!("{op:?} is on no effect chain"),
    };
    let prior = m.values[v.index()].op.traits().effect.unwrap();
    m.replace_all_uses(v, prior.0);
    m.replace_all_uses(to, v);
    rethread(&mut m.values[v.index()].op, EffectId(to));
    for b in &mut m.blocks {
        b.instructions.retain(|&x| x != v);
        if let Some(i) = b.instructions.iter().position(|&x| x == to) {
            b.instructions.insert(i + 1, v);
        }
    }
}

#[test]
fn host_verify_rejects_a_handoff_barrier_with_an_access_on_its_wrong_side() {
    let atomic = || sealed_pairs(store_atomic_load(AtomicOp::Xor, true));
    let store = || {
        let mut target = caps(Width::W32, true);
        target.zero_init_workgroup_memory = true;
        let (mut m, _) = colliding_lds_store(128, false, false);
        let zero = ValueId(m.values.iter().position(|v| v.ty == Ty::U32 && matches!(v.op, Op::Bits(1))).unwrap() as u32);
        let last = *m.blocks[0].instructions.iter().rev().find(|v| m.values[v.index()].ty == Ty::Effect).unwrap();
        let load = ValueId(m.values.len() as u32);
        let at = m.values[last.index()].op.operands().find(|v| m.values[v.index()].ty == Ty::U32).unwrap_or(zero);
        m.values.push(crate::v2::ir::Value { offset: 0, ty: Ty::Effect, op: lds_load(EffectId(last), at), guard: None });
        m.blocks[0].instructions.push(load);
        let got = ValueId(m.values.len() as u32);
        m.values.push(crate::v2::ir::Value { offset: 0, ty: Ty::U32, op: Op::Loaded(EffectId(load)), guard: None });
        m.blocks[0].instructions.push(got);
        let out = ValueId(m.values.len() as u32);
        m.values.push(crate::v2::ir::Value { offset: 0, ty: Ty::Effect, op: lds_store(EffectId(load), at, got), guard: None });
        m.blocks[0].instructions.push(out);
        m.verify().unwrap();
        WavePlan::seal(Wave.lower(on_records(m), paired(target)).unwrap())
    };
    for (plan, want) in [
        (atomic(), "lowered serial atomic missing subgroup handoff barrier"),
        (store(), "lowered serial store missing subgroup handoff barrier"),
    ] {
        let pair = |h: &HostModule| match (h.lowered_serial_atomics.first(), h.lowered_serial_stores.first()) {
            (Some(a), _) => (a.entry_barrier, a.exit_barrier, a.pre, a.merge),
            (_, Some(s)) => (s.entry_barrier, s.exit_barrier, s.pre, s.merge),
            _ => panic!("{want}: a serial region"),
        };
        relowered(&plan).verify_host_only().unwrap();
        let mut late = relowered(&plan);
        let (_, exit, _, merge) = pair(&late);
        let load = late.module.blocks[merge.0].instructions.iter().copied().find(|v| matches!(&late.module.values[v.index()].op, Op::Mem(a) if a.op == MemOp::Load));
        move_effect_after(&mut late.module, exit, load.unwrap_or_else(|| panic!("{want}: a load follows the region")));
        let Err(V2Error::Refused(r)) = late.verify_host_only() else { panic!("{want}: the load ran ahead of the exit barrier") };
        assert_eq!(r.obligation, want);
    }
    let mut early = relowered(&atomic());
    let (entry, pre) = (early.lowered_serial_atomics[0].entry_barrier, early.lowered_serial_atomics[0].pre);
    let last = early.module.blocks[pre.0].instructions.iter().copied().rfind(|v| *v != entry && early.module.values[v.index()].ty == Ty::Effect).unwrap();
    move_effect_after(&mut early.module, last, entry);
    let Err(V2Error::Refused(r)) = early.verify_host_only() else { panic!("a store ran behind the entry barrier") };
    assert_eq!(r.obligation, "lowered serial atomic missing subgroup handoff barrier");
}

#[derive(Clone, Copy, Debug)]
enum Damage {
    Unnamed,
    Unplaced,
    WrongBlock,
    WiderScope,
}

#[test]
fn host_verify_rejects_a_serial_atomic_without_its_handoff_barriers() {
    let plan = sealed_pairs(store_atomic_load(AtomicOp::Xor, true));
    relowered(&plan).verify_host_only().unwrap();
    for damage in [Damage::Unnamed, Damage::Unplaced, Damage::WrongBlock, Damage::WiderScope] {
        for exit in [false, true] {
            let mut host = relowered(&plan);
            let sa = &mut host.lowered_serial_atomics[0];
            let joined = sa.joined;
            let named = if exit { &mut sa.exit_barrier } else { &mut sa.entry_barrier };
            let barrier = *named;
            match damage {
                Damage::Unnamed => *named = ValueId(0),
                Damage::Unplaced | Damage::WrongBlock => {
                    for b in &mut host.module.blocks {
                        b.instructions.retain(|&v| v != barrier);
                    }
                    if matches!(damage, Damage::WrongBlock) {
                        host.module.blocks[joined.0].instructions.push(barrier);
                    }
                }
                Damage::WiderScope => {
                    let Op::Host(HostOp::WorkgroupBarrier { scope, .. }) = &mut host.module.values[barrier.index()].op else {
                        panic!("exit={exit}: the metadata names a barrier");
                    };
                    *scope = HostScope::Workgroup;
                }
            }
            match host.verify_host_only() {
                Err(V2Error::Refused(r)) => {
                    assert_eq!(r.obligation, "lowered serial atomic missing subgroup handoff barrier", "{damage:?} exit={exit}");
                }
                other => panic!("{damage:?} exit={exit}: {other:?}"),
            }
        }
    }
}
