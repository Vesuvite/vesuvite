use super::*;
use crate::v2::contracts::FloatContract;
use crate::v2::ir::{ExecMask, IntOp, MaskOp, MemFlags, SysValue, Ty};
use crate::v2::wave::barriers::BarrierPlan;
use crate::v2::wave::build::*;
use crate::v2::wave::dependence::Mode;
use crate::v2::wave::exchange::ExchangePlan;

fn int(b: &mut Build, block: usize, op: IntOp, x: ValueId, y: ValueId) -> ValueId {
    b.value(block, Ty::U32, Op::Int(op, args(&[x, y])))
}

fn bits(b: &mut Build, c: u32) -> ValueId {
    b.value(0, Ty::U32, Op::Bits(u64::from(c)))
}

fn mask(b: &mut Build, block: usize, op: MaskOp, a: &[ValueId]) -> ValueId {
    b.value(block, Ty::Mask, Op::Mask(op, args(a)))
}

/// `for (i = first(lane); i < bound; i += stride) lds[place(i)] = data;` with the guest's exec mask, frozen index and exec `Select`.
struct Strided {
    size: [u32; 3],
    /// Lanes start at `x * scale`.
    scale: u32,
    stride: u32,
    /// `None` leaves the bound to a user SGPR.
    bound: Option<u32>,
    /// Data type and how far the index is shifted into a byte address.
    ty: Ty,
    shift: u32,
    byte: bool,
    /// The index turns into a `10 x n` transpose before the shift.
    transpose: bool,
    /// Each lane's index stops advancing once the lane leaves; otherwise it runs on.
    freeze: bool,
    /// The store runs on this mask instead of the loop's.
    whole_exec: bool,
}

const E535: Strided =
    Strided { size: [64, 1, 1], scale: 1, stride: 64, bound: Some(100), ty: Ty::U16, shift: 1, byte: false, transpose: false, freeze: true, whole_exec: false };

struct Loop {
    b: Build,
    store: ValueId,
    exit: usize,
    address: ValueId,
}

fn strided(s: &Strided) -> Loop {
    let mut b = Build::cs(Width::W64, s.size);
    b.m.lds_bytes = 32768;
    let x = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let (scale, zero, stride, shift) = (bits(&mut b, s.scale), bits(&mut b, 0), bits(&mut b, s.stride), bits(&mut b, s.shift));
    let bound = match s.bound {
        Some(n) => bits(&mut b, n),
        None => b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0))),
    };
    let first = int(&mut b, 0, IntOp::Mul, x, scale);
    let runs = b.value(0, Ty::BOOL, cmp_lt(first, bound));
    let entered = mask(&mut b, 0, MaskOp::Ballot, &[runs]);
    let data = b.value(0, s.ty, if s.ty == Ty::U32 { Op::Bitcast(x) } else { Op::Bits(7) });
    let (header, exit) = (b.block(), b.block());
    b.jump(0, header);
    b.effect_phi(header);
    let live = b.phi(header, Ty::Mask);
    let i = b.phi(header, Ty::U32);
    let old = b.phi(header, Ty::U32);
    let mut at = i;
    if s.transpose {
        let (magic, ten) = (bits(&mut b, 0xcccc_cccd), bits(&mut b, 10));
        let three = bits(&mut b, 3);
        let hi = int(&mut b, header, IntOp::MulHi { signed: false }, i, magic);
        let q = int(&mut b, header, IntOp::Lshr, hi, three);
        let q10 = int(&mut b, header, IntOp::Mul, q, ten);
        let r = int(&mut b, header, IntOp::Sub, i, q10);
        let r10 = int(&mut b, header, IntOp::Mul, r, ten);
        at = int(&mut b, header, IntOp::Add, r10, q);
    }
    let at = int(&mut b, header, IntOp::Shl, at, shift);
    let on = b.value(header, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[live])));
    let address = b.value(header, Ty::U32, Op::Select { condition: on, yes: at, no: old });
    let store = b.effect(header, |after| {
        let Op::Mem(mut a) = lds_store(after, address, data) else { unreachable!() };
        a.flags = MemFlags { byte: s.byte, ..a.flags };
        if !s.whole_exec {
            a.lanes = ExecMask(live);
        }
        Op::Mem(a)
    });
    let next = int(&mut b, header, IntOp::Add, i, stride);
    let more = b.value(header, Ty::BOOL, cmp_lt(next, bound));
    let again = mask(&mut b, header, MaskOp::Ballot, &[more]);
    let again = mask(&mut b, header, MaskOp::And, &[live, again]);
    let stays = b.value(header, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[again])));
    let kept = b.value(header, Ty::U32, Op::Select { condition: stays, yes: next, no: i });
    let any = b.value(header, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[again])));
    b.branch(header, any, header, exit);
    b.set_phi(live, vec![(edge_id(0, 0), entered), (edge_id(header, 0), again)]);
    b.set_phi(i, vec![(edge_id(0, 0), first), (edge_id(header, 0), if s.freeze { kept } else { next })]);
    b.set_phi(old, vec![(edge_id(0, 0), zero), (edge_id(header, 0), address)]);
    b.effect_phi(exit);
    Loop { b, store, exit, address }
}

fn close(mut l: Loop) -> Loop {
    l.b.close_effect_phis();
    l.b.m.verify().unwrap();
    l
}

fn verdict(s: &Strided) -> Result<(), LaneRefusal> {
    let l = close(strided(s));
    let mut paths = LanePaths::new(&l.b.m, s.size).unwrap();
    paths.private(l.store, &VisitFacts::new(&l.b.m))
}

fn pairs(m: &Module) -> PairPlan {
    PairPlan::plan(m, &caps(Width::W32, true), &Dependence::analyze(m, Mode::Halves)).unwrap()
}

/// The accesses the lane-pairs route fences.
fn fences(m: &Module) -> Vec<ValueId> {
    let route = crate::v2::wave::select(m, &paired(caps(Width::W32, true))).unwrap();
    assert_eq!(route.model, WaveModel::LanePairs);
    route.native_lds.fences
}

fn exchange(m: &Module) -> ExchangePlan {
    let (u, barriers) = BarrierPlan::plan(m).unwrap();
    ExchangePlan::plan_with(m, &caps(Width::W32, true), &u, &barriers, None, FloatContract::Exact).unwrap()
}

#[test]
fn a_console_strided_halfword_store_keeps_its_lanes_apart_on_both_routes() {
    assert_eq!(verdict(&E535), Ok(()));
    let l = close(strided(&E535));
    let p = pairs(&l.b.m);
    assert!(p.stores.is_empty() && p.ordered.is_empty() && fences(&l.b.m).is_empty(), "{p:?}");
    assert_eq!(p.lane_proofs, [LaneProof { guest_offset: l.store.index(), refused: None }]);
    let x = exchange(&l.b.m);
    assert!(x.ordered_lds.is_empty(), "{x:?}");
    assert_eq!(x.lane_proofs, p.lane_proofs);
}

#[test]
fn lanes_stay_apart_over_any_trip_count_while_the_stride_keeps_their_residues() {
    // An unknown bound: lanes leave at unknown times, yet `x + 64 k` never meets another lane's residue, wrap included.
    assert_eq!(verdict(&Strided { bound: None, ..E535 }), Ok(()));
    assert_eq!(verdict(&Strided { bound: None, freeze: false, ..E535 }), Ok(()));
    assert_eq!(verdict(&Strided { size: [128, 1, 1], stride: 1024, bound: None, ty: Ty::U32, shift: 2, ..E535 }), Ok(()));
    // Halfwords share dwords: `x * 2` puts two lanes in one dword, which two field-wide atomics keep apart.
    assert_eq!(verdict(&Strided { bound: None, stride: 128, ..E535 }), Ok(()));
}

#[test]
fn an_address_no_residue_separates_needs_the_exact_bound() {
    let t = Strided { transpose: true, ty: Ty::U32, shift: 2, ..E535 };
    assert_eq!(verdict(&t), Ok(()), "a 10 x 10 transpose of 0..100 is a bijection, and both visits stay below 100");
    assert_eq!(verdict(&Strided { freeze: false, ..t }), Ok(()), "a lane that left may run its index on");
    assert!(verdict(&Strided { bound: Some(120), ..t }).is_err(), "past 100 the transpose repeats cells");
    assert!(verdict(&Strided { bound: None, ..t }).is_err(), "an unknown bound may pass 100");
}

#[test]
fn passes_that_overlap_keep_the_loop() {
    let overlap = Err(LaneRefusal::Overlap);
    // Lane 1's first pass writes where lane 0's second one does.
    assert_eq!(verdict(&Strided { stride: 1, ..E535 }), overlap);
    assert_eq!(verdict(&Strided { stride: 32, bound: None, ..E535 }), overlap, "lane 32 starts where lane 0 goes next");
    assert_eq!(verdict(&Strided { stride: 96, bound: None, ..E535 }), overlap, "96 k meets lane 32 once k is odd");
    assert_eq!(verdict(&Strided { stride: 96, bound: Some(100), ..E535 }), Ok(()), "only lanes 0..4 go again, past every other lane's cell");
    // The element is wider than the lane step.
    assert_eq!(verdict(&Strided { ty: Ty::U32, shift: 1, ..E535 }), overlap);
    assert_eq!(verdict(&Strided { shift: 0, ..E535 }), overlap, "halfwords one byte apart");
    assert_eq!(verdict(&Strided { shift: 0, byte: true, ty: Ty::U32, ..E535 }), Ok(()), "bytes one byte apart");
}

#[test]
fn an_address_that_wraps_onto_another_lane_keeps_the_loop() {
    let far = Strided { scale: 0x0400_0000, stride: 0, bound: None, ty: Ty::U32, shift: 2, ..E535 };
    assert_eq!(verdict(&far), Err(LaneRefusal::Overlap), "lane 16's byte address wraps to lane 0's");
    assert_eq!(verdict(&Strided { scale: 0x0100_0000, ..far }), Ok(()), "control: 64 lanes fill the ring exactly");
}

#[test]
fn a_lane_the_select_does_not_cover_keeps_the_loop() {
    // Every lane stores, but a lane that left the loop still holds the old address, zero for one that never entered.
    assert!(verdict(&Strided { whole_exec: true, bound: Some(32), ..E535 }).is_err());
    // The mask alone decides: with every lane in range the other arm is never read.
    assert_eq!(verdict(&Strided { whole_exec: true, bound: Some(64), ..E535 }), Ok(()));
}

#[test]
fn an_unknown_address_and_an_oversized_group_refuse_by_name() {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    b.m.lds_bytes = 32768;
    let x = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let e = b.effect(0, |after| lds_load(after, x));
    let loaded = b.value(0, Ty::U32, Op::Loaded(EffectId(e)));
    let store = b.effect(0, |after| lds_store(after, loaded, x));
    b.m.verify().unwrap();
    let facts = VisitFacts::new(&b.m);
    let mut paths = LanePaths::new(&b.m, [64, 1, 1]).unwrap();
    assert_eq!(paths.private(store, &facts), Err(LaneRefusal::UnknownAddress));
    assert_eq!(paths.private(e, &facts), Err(LaneRefusal::Access), "a load has no order loop");
    assert_eq!(LanePaths::new(&b.m, [64, 32, 1]).map(drop), Err(LaneRefusal::Launch));
}

/// The loop's barriers also ordered other accesses: a plain store needs its own fence before a read of another lane's cell.
#[test]
fn a_read_of_another_lanes_cell_after_the_loop_gets_a_fence() {
    let read = |barrier_between: bool| {
        let mut l = strided(&E535);
        let x = l.b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let (flip, one) = (bits(&mut l.b, 33), bits(&mut l.b, 1));
        let exit = l.exit;
        if barrier_between {
            l.b.effect(exit, barrier);
        }
        let other = int(&mut l.b, exit, IntOp::Xor, x, flip);
        let at = int(&mut l.b, exit, IntOp::Shl, other, one);
        let load = l.b.effect(exit, |after| lds_load(after, at));
        let v = l.b.value(exit, Ty::U32, Op::Loaded(EffectId(load)));
        l.b.effect(exit, |after| global_store(after, l.address, v));
        (close(l), load)
    };
    // `global_store` needs a 64-bit pointer, so only the plans run here.
    let plan = |between| {
        let (l, load) = read(between);
        (pairs(&l.b.m), fences(&l.b.m), exchange(&l.b.m), load)
    };
    let (p, fenced, x, load) = plan(false);
    assert!(p.stores.is_empty() && x.ordered_lds.is_empty());
    assert_eq!(fenced, [load], "lane pairs");
    assert!(x.sites.iter().any(|s| s.value == load && s.exchange == crate::v2::wave::exchange::Exchange::Fenced), "split halves: {:?}", x.sites);
    let (_, fenced, x, load) = plan(true);
    assert!(fenced.is_empty(), "the guest's barrier already orders them");
    assert!(!x.sites.iter().any(|s| s.value == load));
}

/// Two stores of one loop: their lanes never meet, so neither needs a fence on every pass.
#[test]
fn sibling_stores_of_one_loop_need_no_fence_unless_their_lanes_meet() {
    let two = |apart: u16| {
        let s = Strided { ty: Ty::U32, shift: 3, ..E535 };
        let mut l = strided(&s);
        let data = l.b.value(0, Ty::U32, Op::Bits(9));
        let Op::Mem(first) = l.b.m.values[l.store.index()].op.clone() else { unreachable!() };
        let second = l.b.effect(1, |after| {
            let Op::Mem(mut a) = lds_store(after, l.address, data) else { unreachable!() };
            a.lanes = first.lanes;
            a.address = Address::Lds { address: l.address, offsets: [apart, 0] };
            Op::Mem(a)
        });
        let l = close(l);
        (pairs(&l.b.m), fences(&l.b.m), second)
    };
    let (p, fenced, _) = two(4);
    assert!(p.stores.is_empty() && fenced.is_empty(), "{p:?}");
    let (p, fenced, second) = two(8);
    assert!(p.stores.is_empty(), "each store alone keeps its lanes apart");
    assert!(fenced.contains(&second), "but lane x's second store is lane x + 1's first cell: {fenced:?}");
}
