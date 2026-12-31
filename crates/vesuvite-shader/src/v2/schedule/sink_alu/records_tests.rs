//! Row 9 of the list of places that know host ops by name: a push word goes to its reader, a record is read where it was placed.
use super::tests::{pos, sink_block, val};
use super::*;
use crate::v2::ir::{Args, HostField, IntOp, PushKey};

#[test]
fn a_push_word_sinks_to_its_reader_and_a_read_of_memory_does_not() {
    let push = val(Ty::U32, Op::Host(HostOp::PushWord { key: PushKey::Root { slot: 1, dword: 0 } }));
    let table = val(Ty::U32, Op::Host(HostOp::TableWord { slot: 0, entry: 9, word: 4 }));
    let field = val(Ty::U32, Op::Host(HostOp::HostBlockAddress { field: HostField::FaultRingSize }));
    let base = val(Ty::U64, Op::Host(HostOp::HostBlockAddress { field: HostField::ViewHeap }));
    let pick = val(Ty::U32, Op::Host(HostOp::HeapWord { base: ValueId(2), index: ValueId(3), word: 4 }));
    for (read, sinks) in [(push, true), (table, false), (field, false), (pick, false)] {
        let op = format!("{:?}", read.op);
        let order = sink_block(vec![
            val(Ty::Mask, Op::EntryExec),
            val(Ty::Effect, Op::EntryEffect),
            base.clone(),
            val(Ty::U32, Op::Bits(5)),
            read,
            val(Ty::U32, Op::Bits(7)),
            val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(4), ValueId(5)]))),
        ]);
        assert_eq!(pos(&order, 5) < pos(&order, 4), sinks, "{op}");
        assert!(pos(&order, 4) < pos(&order, 6));
    }
}

/// The index of a pick is worked out right before the read, as before any other pure op.
#[test]
fn what_a_pick_reads_sinks_to_it() {
    let order = sink_block(vec![
        val(Ty::Mask, Op::EntryExec),
        val(Ty::Effect, Op::EntryEffect),
        val(Ty::U64, Op::Host(HostOp::HostBlockAddress { field: HostField::ViewHeap })),
        val(Ty::U32, Op::Bits(5)),
        val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(3), ValueId(3)]))),
        val(Ty::U32, Op::Bits(7)),
        val(Ty::U32, Op::Host(HostOp::HeapWord { base: ValueId(2), index: ValueId(4), word: 4 })),
        val(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(6), ValueId(5)]))),
    ]);
    assert!(pos(&order, 5) < pos(&order, 4));
}
