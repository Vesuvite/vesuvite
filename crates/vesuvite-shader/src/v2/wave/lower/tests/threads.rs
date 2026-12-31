//! The `Threads` route end to end: a proven module leaves the same memory as its wave route, and anything unproven keeps that route.
use std::collections::BTreeMap;

use super::workgroup_oracle::{Ran, pointer, run_workgroup};
use super::*;
use crate::HwStage;
use crate::v2::contracts::{Convergence, FloatContract, RELEASED, Released, Remap, V2Options, Validation};
use crate::v2::driver::{Observer, run_attempt, run_bound};
use crate::v2::thread_form::Reason;
use crate::v2::wave::barriers::BarrierPlan;
use crate::v2::wave::{RoutePlan, ThreadForm, threads};

pub(super) const LANES: u32 = 128;

pub(super) fn thread_options() -> V2Options {
    V2Options { float: FloatContract::NvObservation, ..options(split_target()) }
}

fn exec_edge(to: usize, exec: ValueId) -> Edge {
    Edge { to: BlockId(to), exec: ExecMask(exec) }
}

/// `slot(b, block, v, base) = v * 4 + base`, an LDS byte address.
pub(super) fn slot(b: &mut Build, block: usize, v: ValueId, base: u64) -> ValueId {
    let (two, base) = (b.value(block, Ty::U32, Op::Bits(2)), b.value(block, Ty::U32, Op::Bits(base)));
    let byte = b.value(block, Ty::U32, Op::Int(IntOp::Shl, args(&[v, two])));
    b.value(block, Ty::U32, Op::Int(IntOp::Add, args(&[byte, base])))
}

fn masked_store(after: crate::v2::ir::EffectId, address: ValueId, data: ValueId, lanes: ValueId) -> Op {
    let mut op = lds_store(after, address, data);
    if let Op::Mem(a) = &mut op {
        a.lanes = ExecMask(lanes);
    }
    op
}

/// `M = lane < 64 && lane is odd; x = lane; if any(M) { lds[lane] = lane + 7 for M; x = lane + 7 for M }; lds[128 + lane] = x`.
/// The second wave skips the arm, and the first wave's even lanes run it masked.
fn skipped_arm() -> Module {
    let mut b = Build::cs(Width::W64, [LANES, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let [zero, one, seven, half] = [0, 1, 7, 64].map(|k| b.value(0, Ty::U32, Op::Bits(k)));
    let bit = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[lane, one])));
    let odd = b.value(0, Ty::BOOL, cmp_lt(zero, bit));
    let low = b.value(0, Ty::BOOL, cmp_lt(lane, half));
    let odds = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[odd])));
    let lows = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[low])));
    let m = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[odds, lows])));
    let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[m])));
    let own = slot(&mut b, 0, lane, 0);
    let out = slot(&mut b, 0, lane, 4 * u64::from(LANES));
    let (arm, merge) = (b.block(), b.block());
    b.m.blocks[0].terminator = Terminator::If { condition: any, yes: exec_edge(arm, m), no: exec_edge(merge, ValueId(0)) };
    b.m.blocks[arm].exec = ExecMask(m);
    b.effect_phi(arm);
    let more = b.value(arm, Ty::U32, Op::Int(IntOp::Add, args(&[lane, seven])));
    b.effect(arm, |after| masked_store(after, own, more, m));
    let mine = b.value(arm, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[m])));
    let kept = b.value(arm, Ty::U32, Op::Select { condition: mine, yes: more, no: lane });
    b.jump(arm, merge);
    b.effect_phi(merge);
    let x = b.phi(merge, Ty::U32);
    b.set_phi(x, vec![(edge_id(0, 1), lane), (edge_id(arm, 0), kept)]);
    b.effect(merge, |after| lds_store(after, out, x));
    b.m.lds_bytes = 8 * LANES;
    b.close_effect_phis();
    b.m.verify().unwrap();
    b.m
}

/// Lane `l` leaves after `(l & 3) + 1` passes, each adding the pass to what it stores in the end; the wave runs until all have left.
fn loop_left_lane_by_lane() -> Module {
    let mut b = Build::cs(Width::W64, [LANES, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let [zero, one, three] = [0, 1, 3].map(|k| b.value(0, Ty::U32, Op::Bits(k)));
    let last = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[lane, three])));
    let own = slot(&mut b, 0, lane, 0);
    let [head, body, brk, cont, exit] = [(); 5].map(|()| b.block());
    b.jump(0, head);
    b.effect_phi(head);
    let running = b.phi(head, Ty::Mask);
    let pass = b.phi(head, Ty::U32);
    let sum = b.phi(head, Ty::U32);
    b.jump(head, body);
    b.effect_phi(body);
    let added = b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[sum, pass])));
    let mine = b.value(body, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[running])));
    let next_sum = b.value(body, Ty::U32, Op::Select { condition: mine, yes: added, no: sum });
    let next = b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[pass, one])));
    let done = b.value(body, Ty::BOOL, cmp_eq(pass, last));
    let leaving = b.value(body, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[done])));
    let rest = b.value(body, Ty::Mask, Op::Mask(MaskOp::AndN2, args(&[running, leaving])));
    let any = b.value(body, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[rest])));
    b.branch(body, any, cont, brk);
    for block in [body, cont, brk] {
        b.m.blocks[block].exec = ExecMask(if block == body { running } else { rest });
    }
    b.m.blocks[head].exec = ExecMask(running);
    b.m.blocks[head].terminator = Terminator::Jump(exec_edge(body, running));
    b.m.blocks[body].terminator = Terminator::If { condition: any, yes: exec_edge(cont, rest), no: exec_edge(brk, rest) };
    b.effect_phi(cont);
    b.m.blocks[cont].terminator = Terminator::Continue(exec_edge(head, rest));
    b.effect_phi(brk);
    b.m.blocks[brk].terminator = Terminator::Break(exec_edge(exit, ValueId(0)));
    b.set_phi(running, vec![(edge_id(0, 0), ValueId(0)), (edge_id(cont, 0), rest)]);
    b.set_phi(pass, vec![(edge_id(0, 0), zero), (edge_id(cont, 0), next)]);
    b.set_phi(sum, vec![(edge_id(0, 0), lane), (edge_id(cont, 0), next_sum)]);
    b.effect_phi(exit);
    let total = b.phi(exit, Ty::U32);
    b.set_phi(total, vec![(edge_id(brk, 0), next_sum)]);
    b.effect(exit, |after| lds_store(after, own, total));
    b.m.lds_bytes = 4 * LANES;
    b.close_effect_phis();
    b.m.verify().unwrap();
    b.m
}

/// `if any(odd) { lds[lane] = lane + 7 for the odd }; barrier; x = lds[(lane + 1) % 128]; barrier; lds[128 + lane] = x`: neighbours meet over waves.
fn barrier_between_store_and_load() -> Module {
    let mut b = Build::cs(Width::W64, [LANES, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let [zero, one, seven, wrap] = [0, 1, 7, LANES as u64 - 1].map(|k| b.value(0, Ty::U32, Op::Bits(k)));
    let bit = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[lane, one])));
    let odd = b.value(0, Ty::BOOL, cmp_lt(zero, bit));
    let m = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[odd])));
    let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[m])));
    let own = slot(&mut b, 0, lane, 0);
    let next = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lane, one])));
    let next = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[next, wrap])));
    let neighbour = slot(&mut b, 0, next, 0);
    let out = slot(&mut b, 0, lane, 4 * u64::from(LANES));
    let (arm, merge) = (b.block(), b.block());
    b.m.blocks[0].terminator = Terminator::If { condition: any, yes: exec_edge(arm, m), no: exec_edge(merge, ValueId(0)) };
    b.m.blocks[arm].exec = ExecMask(m);
    b.effect_phi(arm);
    let more = b.value(arm, Ty::U32, Op::Int(IntOp::Add, args(&[lane, seven])));
    b.effect(arm, |after| masked_store(after, own, more, m));
    b.jump(arm, merge);
    b.effect_phi(merge);
    b.effect(merge, barrier);
    let read = b.effect(merge, |after| lds_load(after, neighbour));
    let x = b.value(merge, Ty::U32, Op::Loaded(EffectId(read)));
    b.effect(merge, barrier);
    b.effect(merge, |after| lds_store(after, out, x));
    b.m.lds_bytes = 8 * LANES;
    b.close_effect_phis();
    b.m.verify().unwrap();
    b.m
}

fn thread_plan(m: &Module, name: &str) -> WavePlan {
    let o = thread_options();
    let alone = threads::propose(m, &o).unwrap_or_else(|why| panic!("{name}: {why:?}"));
    alone.verify().unwrap();
    let plan = WavePlan::lower_threads_observed(alone, o, 0, &mut ()).unwrap_or_else(|e| panic!("{name}: {e:?}"));
    encode_and_validate(&plan, name);
    plan
}

fn words(of: impl Fn(u32) -> u32) -> impl Iterator<Item = u32> {
    (0..LANES).map(of)
}

#[test]
fn threads_leave_the_memory_their_wave_left() {
    let odd = |l: u32| l & 1 != 0;
    let low = |l: u32| if odd(l) && l < 64 { l + 7 } else { 0 };
    let sums = |l: u32| l + (l & 3) * ((l & 3) + 1) / 2;
    let stored = |l: u32| if odd(l) { l + 7 } else { 0 };
    // The oracle keeps a mask as each lane's own bit, so it cannot run the votes this loop's wave takes on mask words.
    let cases: [(&str, bool, Module, Vec<u32>); 3] = [
        ("skipped arm", true, skipped_arm(), words(low).chain(words(|l| if low(l) != 0 { low(l) } else { l })).collect()),
        ("loop", false, loop_left_lane_by_lane(), words(sums).collect()),
        ("barrier", true, barrier_between_store_and_load(), words(stored).chain(words(|l| stored((l + 1) % LANES))).collect()),
    ];
    for (name, waves, m, want) in cases {
        let alone = thread_plan(&m, name);
        let e = alone.execution();
        assert_eq!((e.model, e.pinned, e.remap, e.physical, e.convergence), (WaveModel::Threads, Some(Width::W32), Remap::Identity, Some([LANES, 1, 1]), Convergence::Independent), "{name}");
        // The oracle runs lane pairs, not a split's mask exchange.
        let o = V2Options { pair_lanes: true, ..thread_options() };
        let wave = WavePlan::seal(Wave.lower(clone_module(&m), o).unwrap_or_else(|e| panic!("{name}: {e:?}")));
        assert_ne!(wave.model(), WaveModel::Threads, "{name}");
        for seed in 0..6 {
            for (route, host) in [("wave", wave.host()), ("threads", alone.host())].into_iter().skip(usize::from(!waves)) {
                let Ran { lds, races, .. } = run_workgroup(host, seed, &[], &BTreeMap::new());
                assert_eq!((lds, races), (want.clone(), 0), "{name} {route} seed={seed}");
            }
        }
    }
}

/// `M = lane is odd; if any(M) { lds[lane] = first lane of M for M }`, and that read: no lane knows it alone, nor which lane to ask.
fn first_of_some_lanes() -> (Module, ValueId) {
    let mut b = Build::cs(Width::W64, [LANES, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let [zero, one] = [0, 1].map(|k| b.value(0, Ty::U32, Op::Bits(k)));
    let bit = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[lane, one])));
    let odd = b.value(0, Ty::BOOL, cmp_lt(zero, bit));
    let m = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[odd])));
    let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[m])));
    let own = slot(&mut b, 0, lane, 0);
    let (arm, merge) = (b.block(), b.block());
    b.m.blocks[0].terminator = Terminator::If { condition: any, yes: exec_edge(arm, m), no: exec_edge(merge, ValueId(0)) };
    b.m.blocks[arm].exec = ExecMask(m);
    b.effect_phi(arm);
    let first = b.value(arm, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lane])));
    b.effect(arm, |after| masked_store(after, own, first, m));
    b.jump(arm, merge);
    b.effect_phi(merge);
    b.m.lds_bytes = 4 * LANES;
    b.close_effect_phis();
    b.m.verify().unwrap();
    (b.m, first)
}

/// The route decision of the last plan the driver handed out.
#[derive(Default)]
struct Routed(Option<RoutePlan>);

impl Observer for Routed {
    fn planned(&mut self, plan: &WavePlan) {
        self.0 = Some(plan.route().clone());
    }
}

fn drive(m: Module) -> (RoutePlan, Vec<u32>) {
    let mut seen = Routed::default();
    let out = run_attempt(m, threads::propose, &thread_options(), 0, Validation::Required, &mut seen).unwrap();
    (seen.0.expect("planned"), out.view().words.to_vec())
}

fn wave_words(m: Module) -> Vec<u32> {
    let plan = WavePlan::seal(Wave.lower(m, thread_options()).unwrap());
    plan.emit(&Emitter).unwrap().view().words.to_vec()
}

#[test]
fn a_proven_module_takes_the_route_and_a_refused_one_keeps_its_own_words() {
    let (route, _) = drive(skipped_arm());
    assert_eq!((route.model, route.threads), (WaveModel::Threads, ThreadForm::Taken));

    let (m, first) = first_of_some_lanes();
    let (route, words) = drive(clone_module(&m));
    assert_ne!(route.model, WaveModel::Threads);
    let ThreadForm::Refused(why) = &route.threads else { panic!("{:?}", route.threads) };
    assert!(why.iter().any(|r| r.reason == Reason::VaryingFirstLane && r.value == first), "{why:?}");
    assert_eq!(words, wave_words(m), "the wave route is untouched");
}

#[test]
fn a_compute_module_keeps_its_waves_until_compute_is_released() {
    let mut seen = Routed::default();
    let out = run_bound(skipped_arm(), &thread_options(), 0, Validation::Required, &mut seen).unwrap();
    let route = seen.0.expect("planned");
    assert_ne!(route.model, WaveModel::Threads);
    assert_eq!(route.threads, ThreadForm::Held);
    assert_eq!(out.view().words.to_vec(), wave_words(skipped_arm()));
}

#[test]
fn a_mesh_keeps_its_waves_where_the_thread_form_is_switched_off() {
    for exact_minmax in [false, true] {
        let held = |stage, threads| threads::held(stage, Released { threads, exact_minmax, ..RELEASED });
        assert_eq!([held(HwStage::Ms, false), held(HwStage::Ms, true)], [true, false]);
        assert_eq!([held(HwStage::Cs, false), held(HwStage::Cs, true)], [true, true]);
    }
    let mut mesh = skipped_arm();
    mesh.stage = HwStage::Ms;
    mesh.verify().unwrap();
    let offered = threads::offer(&mesh, &thread_options());
    assert_eq!(matches!(offered, Err(ThreadForm::Held)), !RELEASED.threads, "{:?}", offered.err());
    assert!(threads::propose(&mesh, &thread_options()).is_ok(), "only the switch holds it");
}

#[test]
fn a_thread_module_the_route_refuses_leaves_the_waves_running_and_says_why() {
    let m = skipped_arm();
    let mut seen = Routed::default();
    // The guest module itself votes, so it stands for a thread module the prover got wrong.
    let out = run_attempt(clone_module(&m), |m, _| Ok(clone_module(m)), &thread_options(), 0, Validation::Required, &mut seen).unwrap();
    let route = seen.0.expect("planned");
    assert_ne!(route.model, WaveModel::Threads);
    assert!(matches!(route.threads, ThreadForm::Dropped(r) if r.obligation == "thread module reads a lane mask as data"), "{:?}", route.threads);
    assert_eq!(out.view().words.to_vec(), wave_words(m));
}

#[test]
fn no_invocation_loads_for_the_group() {
    let (m, load) = uniform_load_the_group_overwrites();
    let (_, plan) = BarrierPlan::plan(&m).expect("a leader broadcast makes the barrier uniform");
    assert_eq!(plan.broadcast_loads(&m), FxSet::from_iter([load]));
    let Err(V2Error::Refused(r)) = BarrierPlan::plan_alone(&m).map(|_| ()) else { panic!("must refuse") };
    assert_eq!(r.obligation, "barrier control is not workgroup-uniform");
}

/// `lds[lane] = make(lane, own ballot)` as a module handed to the route without a proof.
fn unproven(make: impl FnOnce(&mut Build, ValueId, ValueId) -> ValueId) -> Result<WavePlan, V2Error> {
    let mut b = Build::cs(Width::W64, [LANES, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let five = b.value(0, Ty::U32, Op::Bits(5));
    let c = b.value(0, Ty::BOOL, cmp_lt(lane, five));
    let mask = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[c])));
    let data = make(&mut b, lane, mask);
    let own = slot(&mut b, 0, lane, 0);
    b.effect(0, |after| masked_store(after, own, data, mask));
    b.m.lds_bytes = 4 * LANES;
    b.m.verify().unwrap();
    WavePlan::lower_threads_observed(b.m, thread_options(), 0, &mut ())
}

#[test]
fn the_certificate_refuses_every_look_at_another_lane() {
    let plan = unproven(|_, lane, _| lane).unwrap();
    encode_and_validate(&plan, "own bit");
    type Make = fn(&mut Build, ValueId, ValueId) -> ValueId;
    let cases: [(&str, Make, &str); 5] = [
        ("first lane", |b, lane, _| b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lane]))), "thread module reads another lane"),
        ("count", |b, _, mask| b.value(0, Ty::U32, Op::Mask(MaskOp::Count, args(&[mask]))), "thread module reads a lane mask as data"),
        ("vote", |b, lane, mask| {
            let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[mask])));
            let zero = b.value(0, Ty::U32, Op::Bits(0));
            b.value(0, Ty::U32, Op::Select { condition: any, yes: lane, no: zero })
        }, "thread module reads a lane mask as data"),
        ("lanes below", |b, _, mask| {
            let zero = b.value(0, Ty::U32, Op::Bits(0));
            b.value(0, Ty::U32, Op::Mask(MaskOp::Mbcnt { high: false }, args(&[mask, zero])))
        }, "thread module reads a lane mask as data"),
        ("mask logic", |b, lane, mask| {
            let rest = b.value(0, Ty::Mask, Op::Mask(MaskOp::Not, args(&[mask])));
            let zero = b.value(0, Ty::U32, Op::Bits(0));
            let other = slot(b, 0, lane, 0);
            b.effect(0, |after| masked_store(after, other, zero, rest));
            lane
        }, "thread module gates an operation by a mask that is not the thread's own bit"),
    ];
    for (name, make, want) in cases {
        let Err(V2Error::Refused(r)) = unproven(make) else { panic!("{name} must refuse") };
        assert_eq!(r.obligation, want, "{name}");
    }
}

#[test]
fn a_thread_reads_its_lane_number_without_a_mask() {
    let mut b = Build::cs(Width::W64, [LANES, 1, 1]);
    let id = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let (all, zero) = (b.value(0, Ty::Mask, Op::Bits(u64::MAX)), b.value(0, Ty::U32, Op::Bits(0)));
    let low = b.value(0, Ty::U32, Op::Mask(MaskOp::Mbcnt { high: false }, args(&[all, zero])));
    let lane = b.value(0, Ty::U32, Op::Mask(MaskOp::Mbcnt { high: true }, args(&[all, low])));
    let own = slot(&mut b, 0, id, 0);
    b.effect(0, |after| lds_store(after, own, lane));
    b.m.lds_bytes = 4 * LANES;
    b.m.verify().unwrap();
    let plan = WavePlan::lower_threads_observed(b.m, thread_options(), 0, &mut ()).unwrap();
    encode_and_validate(&plan, "lane number");
    let ran = run_workgroup(plan.host(), 3, &[], &BTreeMap::new());
    assert_eq!(ran.lds, words(|l| l % 64).collect::<Vec<_>>());
}

#[test]
fn a_barrier_some_threads_miss_refuses() {
    let mut b = Build::cs(Width::W64, [LANES, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let five = b.value(0, Ty::U32, Op::Bits(5));
    let c = b.value(0, Ty::BOOL, cmp_lt(lane, five));
    let (arm, merge) = (b.block(), b.block());
    b.branch(0, c, arm, merge);
    b.effect_phi(arm);
    b.effect(arm, barrier);
    b.jump(arm, merge);
    b.effect_phi(merge);
    b.close_effect_phis();
    b.m.verify().unwrap();
    let Err(V2Error::Refused(r)) = WavePlan::lower_threads_observed(b.m, thread_options(), 0, &mut ()) else { panic!("must refuse") };
    assert_eq!(r.obligation, "barrier control is not workgroup-uniform");
}

/// `x = global[0x1000]; if x == 0 { barrier }; global[0x1000] = 0`, and the load.
fn uniform_load_the_group_overwrites() -> (Module, ValueId) {
    let mut b = Build::cs(Width::W64, [LANES, 1, 1]);
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let at = pointer(&mut b, 0x1000);
    let read = b.effect(0, |after| {
        let mut op = global_store(after, at, zero);
        if let Op::Mem(a) = &mut op {
            (a.op, a.data, a.result) = (crate::v2::ir::MemOp::Load, args(&[]), Some(Ty::U32));
        }
        op
    });
    let x = b.value(0, Ty::U32, Op::Loaded(EffectId(read)));
    let c = b.value(0, Ty::BOOL, cmp_eq(x, zero));
    let (arm, merge) = (b.block(), b.block());
    b.branch(0, c, arm, merge);
    b.effect_phi(arm);
    b.effect(arm, barrier);
    b.jump(arm, merge);
    b.effect_phi(merge);
    b.effect(merge, |after| global_store(after, at, zero));
    b.close_effect_phis();
    b.m.verify().unwrap();
    (b.m, read)
}
