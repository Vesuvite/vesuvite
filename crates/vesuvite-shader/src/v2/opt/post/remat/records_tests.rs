//! Row 6 of the list of places that know host ops by name: under pressure a push word is read again, a record in memory never is.
use super::tests::{add_hot_pressure, block_of, low_cfg, make_chain, native_host, run_with_cfg};
use super::*;
use crate::v2::ir::{HostField, PushKey};
use crate::v2::wave::build::*;
use vesuvite_gpu_abi::push_plan::Kind;

const SLOT: HostOp = HostOp::PushWord { key: PushKey::Plan { slot: 1, entry: 5, kind: Kind::Slot, half: 0 } };
const TABLE: HostOp = HostOp::TableWord { slot: 0, entry: 5, word: 4 };
const FIELD: HostOp = HostOp::HostBlockAddress { field: HostField::FaultRingSize };

/// `make` at the entry, read there and behind a block without room for it, or only behind it; the host after the pass and the value.
fn under_pressure(read_at_entry: bool, make: impl Fn(&mut Build, ValueId) -> ValueId) -> (HostModule, Option<ValueId>, HostOp) {
    let (mut b, lid, sgpr) = make_chain(3);
    let x = make(&mut b, sgpr);
    let Op::Host(op) = b.m.values[x.index()].op else { panic!("a host op") };
    if read_at_entry {
        b.effect(0, |a| lds_store(a, lid, x));
    }
    add_hot_pressure(&mut b, 1, lid, 20);
    b.effect(2, |a| lds_store(a, lid, x));
    b.close_effect_phis();
    let mut host = native_host(b);
    host.verify().unwrap();
    let (_, _, remap) = run_with_cfg(&mut host, low_cfg());
    host.verify().unwrap();
    (host, remap.values.kept(x), op)
}

/// The blocks that read `op`, whatever its operands.
fn read_in(host: &HostModule, op: HostOp) -> Vec<usize> {
    let same = |h: &HostOp| std::mem::discriminant(h) == std::mem::discriminant(&op);
    let reads = |b: &usize| host.module.blocks[*b].instructions.iter().any(|v| matches!(&host.module.values[v.index()].op, Op::Host(h) if same(h)));
    (0..host.module.blocks.len()).filter(reads).collect()
}

fn literal(op: HostOp) -> impl Fn(&mut Build, ValueId) -> ValueId {
    move |b, _| b.value(0, Ty::U32, Op::Host(op))
}

#[test]
fn a_push_word_is_read_again_behind_the_pressure() {
    let (host, _, op) = under_pressure(true, literal(SLOT));
    assert_eq!(read_in(&host, op), [0, 2]);
    let (host, _, op) = under_pressure(false, literal(SLOT));
    assert_eq!(read_in(&host, op), [2]);
}

#[test]
fn a_record_word_read_at_entry_stays_there() {
    for op in [TABLE, FIELD] {
        for read_at_entry in [true, false] {
            let (host, kept, _) = under_pressure(read_at_entry, literal(op));
            assert_eq!(read_in(&host, op), [0], "{op:?}, read at entry: {read_at_entry}");
            assert_eq!(block_of(&host, kept.unwrap()), Some(0));
        }
    }
}

#[test]
fn a_pick_is_never_read_twice() {
    let pick = |b: &mut Build, index: ValueId| {
        let base = b.value(0, Ty::U64, Op::Host(HostOp::HostBlockAddress { field: HostField::ViewHeap }));
        b.value(0, Ty::U32, Op::Host(HostOp::HeapWord { base, index, word: 4 }))
    };
    for read_at_entry in [true, false] {
        let (host, _, op) = under_pressure(read_at_entry, pick);
        assert_eq!(read_in(&host, op).len(), 1, "read at entry: {read_at_entry}");
    }
}
