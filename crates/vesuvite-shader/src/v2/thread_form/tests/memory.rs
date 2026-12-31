//! The order lanes give their accesses.
use super::*;
use crate::v2::wave::build::{barrier, edge_id, global_store, lds_atomic_add};

/// Each lane stores to its word, then reads its neighbour's.
fn neighbours(fenced: bool, in_arm: bool) -> Module {
    let mut k = Kit::new(100);
    let (one, four) = (k.k(1), k.k(4));
    let mut at = 0;
    let mut lanes = k.all;
    if in_arm {
        lanes = k.some_lanes(0, k.lane);
        let ask = k.any(0, lanes);
        at = k.arm(0, ask).0;
    }
    let x = k.noise(at, k.lane);
    k.keep(at, 0, x, lanes);
    if fenced {
        k.b.effect(at, barrier);
    }
    let next = k.int(at, IntOp::Xor, &[k.lane, one]);
    let address = k.int(at, IntOp::Mul, &[next, four]);
    let y = k.read(at, address, lanes);
    k.keep(at, 1, y, lanes);
    k.done()
}

#[test]
fn lanes_with_only_the_order_of_instructions_get_a_barrier() {
    accepted(&neighbours(true, false));
    let m = neighbours(false, false);
    let (t, _) = accepted(&m);
    assert!(t.values.iter().any(|v| matches!(&v.op, Op::Io(io) if matches!(io.op, IoOp::Barrier { .. }))));
    let open = judge(&m, &forced(&m), SEEDS).unwrap();
    assert!(open.races > 0 && open.differences.iter().any(|(_, o)| o.what == "operand"), "{open:?}");
}

/// No place in the arm is one every thread of the group comes by.
#[test]
fn a_barrier_nobody_can_place_refuses() {
    refused(&neighbours(false, true), Reason::SharedOrder, &["order"]);
}

/// `lds[lane & 1] = data`: the last lane wins.
fn one_word(own: bool) -> Module {
    let mut k = Kit::new(64);
    let (one, four) = (k.k(1), k.k(4));
    let half = k.int(0, IntOp::And, &[k.lane, one]);
    let (address, data) = if own { (k.int(0, IntOp::Mul, &[half, four]), k.lane) } else { (four, one) };
    k.write(0, address, data, k.all);
    k.done()
}

#[test]
fn lanes_that_write_one_word_have_to_write_the_same() {
    accepted(&one_word(false));
    refused(&one_word(true), Reason::SelfOrder, &["last lane"]);
}

/// Counting up shared memory: free as long as nobody reads what the count was.
#[test]
fn shared_counters_may_not_be_read_back() {
    let build = |read: bool| {
        let mut k = Kit::new(100);
        let four = k.k(4);
        let add = k.b.effect(0, |after| {
            let mut op = lds_atomic_add(after, four, four);
            if let (false, Op::Mem(a)) = (read, &mut op) {
                a.op = MemOp::Atomic { op: AtomicOp::Add, returns: false };
                a.result = None;
            }
            op
        });
        let out = if read { k.b.value(0, Ty::U32, Op::Loaded(EffectId(add))) } else { four };
        k.keep(0, 1, out, k.all);
        k.done()
    };
    accepted(&build(false));
    let m = build(true);
    assert!(refusals(&m).contains(&Reason::SelfOrder));
}

/// A counter of a buffer for the lanes in `lanes`.
fn count(k: &mut Kit, at: usize, returns: bool, lanes: ValueId) -> ValueId {
    let place = k.b.value(0, Ty::U64, Op::Bits(0x1000));
    let id = k.b.effect(at, |after| {
        let mut op = global_store(after, place, k.lane);
        if let Op::Mem(a) = &mut op {
            a.op = MemOp::Atomic { op: AtomicOp::Add, returns };
            a.result = returns.then_some(Ty::U32);
        }
        op
    });
    k.lanes(id, lanes);
    id
}

/// Buffer counters in a loop: lanes of one pass have no order, passes do.
#[test]
fn a_pass_orders_the_counters_of_a_buffer() {
    let build = |returns: bool| {
        let mut k = Kit::new(64);
        let (zero, one, three) = (k.k(0), k.k(1), k.k(3));
        let (body, exit) = (k.block(), k.block());
        k.b.jump(0, body);
        let pass = k.b.phi(body, Ty::U32);
        let add = count(&mut k, body, returns, ValueId(0));
        let next = k.add(body, pass, one);
        if returns {
            let old = k.b.value(body, Ty::U32, Op::Loaded(EffectId(add)));
            k.keep(body, 0, old, k.all);
        }
        let more = k.b.value(body, Ty::BOOL, crate::v2::wave::build::cmp_lt(next, three));
        k.b.branch(body, more, body, exit);
        k.b.set_phi(pass, vec![(edge_id(0, 0), zero), (edge_id(body, 0), next)]);
        k.done()
    };
    accepted(&build(false));
    // All threads pass here equally often, so a barrier orders the passes.
    let m = build(true);
    accepted(&m);
    assert!(judge(&m, &forced(&m), SEEDS).unwrap().races > 0);
    // Threads leave this loop one by one: no barrier can stand in it.
    let own = |returns: bool| {
        let mut k = Kit::new(64);
        let p = super::loops::looped(&mut k, true);
        count(&mut k, p.body, returns, p.live);
        k.keep(p.body, 0, p.own, p.live);
        k.done()
    };
    accepted_apart(&own(false));
    refused(&own(true), Reason::SelfOrder, &["order"]);
}

/// Two stores to one place of a buffer by different lanes: the second instruction wins in a wave.
#[test]
fn a_buffer_keeps_the_order_of_two_stores() {
    let build = |same: bool| {
        let mut k = Kit::new(64);
        let (eight, last) = (k.k(8), k.k(63));
        let base = k.b.value(0, Ty::U64, Op::Bits(0x1000));
        let store = |k: &mut Kit, lane: ValueId| {
            let at = k.int(0, IntOp::Mul, &[lane, eight]);
            let zero = k.k(0);
            let at = k.b.value(0, Ty::U64, Op::Compose(vec![at, zero]));
            let at = k.b.value(0, Ty::U64, Op::Int(IntOp::Add, args(&[at, base])));
            let data = k.noise(0, lane);
            let data = k.add(0, data, k.lane);
            k.b.effect(0, |after| global_store(after, at, data));
        };
        let lane = k.lane;
        store(&mut k, lane);
        if !same {
            let other = k.int(0, IntOp::Xor, &[lane, last]);
            store(&mut k, other);
        }
        k.done()
    };
    accepted(&build(true));
    let m = build(false);
    // The barrier the prover adds puts the order back; without it the referee sees the race.
    accepted(&m);
    let open = judge(&m, &forced(&m), SEEDS).unwrap();
    assert!(open.differences.iter().any(|(_, o)| o.what == "order"), "{open:?}");
}

/// The place's content is a matter of chance, as all lanes of one store write it; that the read comes later is not.
#[test]
fn chance_among_lanes_excuses_no_order_between_instructions() {
    let mut k = Kit::new(64);
    let place = k.b.value(0, Ty::U64, Op::Bits(0x1000));
    k.b.effect(0, |after| global_store(after, place, k.lane));
    let load = k.b.effect(0, |after| {
        let mut op = global_store(after, place, k.lane);
        if let Op::Mem(a) = &mut op {
            (a.op, a.result, a.data) = (MemOp::Load, Some(Ty::U32), args(&[]));
        }
        op
    });
    let x = k.b.value(0, Ty::U32, Op::Loaded(EffectId(load)));
    k.keep(0, 0, x, k.all);
    let m = k.done();
    accepted(&m);
    let open = judge(&m, &forced(&m), SEEDS).unwrap();
    assert!(open.differences.iter().any(|(_, o)| o.what == "order"), "{open:?}");
}
