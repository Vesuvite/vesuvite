//! What a recording says of the tables a bind named: the title rewrites a persistent one in every frame, so its bytes are in the recording or nowhere.

use vesuvite_gpu_abi::view_record::NULL_TABLE;

use super::super::super::live_tests::{PERSISTENT, in_memory, memory, pipeline};
use super::*;
use crate::descriptor::cardrec::{TableNote, bound, versions};
use crate::tablefill::test_tables::{layout, persistent_table};

/// What a recording keeps of one bind of `p` on `list`.
fn said(b: &mut Bench, list: &HostList, p: &HostPipeline) -> v1::RecordsBindSnapshot {
    let mut scope = begin_op_scope(list.id(), list.recording().cmd());
    assert!(b.state.bind(list, p, true));
    let plan = scope.take_captured_plan().expect("the recording asked for it");
    drop(scope);
    next_capture_window();
    plan.records.expect("on records")
}

fn table_of(slot: u8, said: &v1::RecordsBindSnapshot) -> (v1::BoundTableKind, u32, Vec<(u32, Vec<u32>)>) {
    let table = said.tables.iter().find(|table| table.root_slot == slot.into()).expect("each table by its root slot");
    (table.kind(), table.card, table.entries.iter().map(|entry| (entry.entry, entry.words.clone())).collect())
}

#[test]
fn a_bind_on_a_version_is_recorded_with_what_the_version_holds() {
    if !alone("tables::a_bind_on_a_version_is_recorded_with_what_the_version_holds") {
        return;
    }
    let mut b = Bench::new();
    let session = TempVeprof::start();
    let at = b.buffer(4096, 0x3c);
    let wanted = vec![want(TABLE, 1, What::Slot), want(PERSISTENT, 1, What::Check { end: 128 })];
    let mut p = pipeline(1, wanted, Some(PERSISTENT));
    in_memory(&mut p, 2);
    let word = |slot| usize::from(p.layout.plan().first.as_ref().unwrap().root(slot).expect("a table").at);
    let (pushed, plain) = (word(PERSISTENT), word(TABLE));
    let table = b.table(&[memory(7), memory(8)]);
    persistent_table(layout(2, [&[0], &[], &[1]]), table);
    let list = b.list();
    let _live = list.recording();
    let TableNote::Version(version) = bound(table, list.live_serial()) else { panic!("a persistent table has a version") };
    b.state.set_table(true, PERSISTENT.into(), table, TableNote::Version(Arc::clone(&version)));

    let first = said(&mut b, &list, &p);
    let held = |of: &versions::TableVersion| of.records().iter().enumerate().map(|(entry, words)| (entry as u32, words.to_vec())).collect::<Vec<_>>();
    assert_ne!(version.card(), table as u32, "the title's own address is not what the shaders were given");
    assert_eq!(table_of(PERSISTENT, &first), (v1::BoundTableKind::Version, version.card(), held(&version)));
    assert_eq!(held(&version), [(0, memory(7).to_vec()), (1, memory(8).to_vec())]);
    assert_eq!((first.push[pushed], &first.own_tables[..]), (version.card(), &[u32::from(PERSISTENT)][..]));
    assert_eq!((table_of(TABLE, &first), first.push[plain]), ((v1::BoundTableKind::Nulls, NULL_TABLE.at as u32, vec![]), NULL_TABLE.at as u32), "the title set none there");

    // A record without a place on the card: the bind has a table of its own, and that is what the shaders read.
    let late = vec![b.record(&typed(at, 64)), b.record(&View::Constant(at + 256, 256))];
    let version = versions::for_a_bind(late.clone()).expect("room");
    b.state.set_table(true, PERSISTENT.into(), table, TableNote::Version(Arc::clone(&version)));
    let title = b.set(TABLE, &[null(0), late[0]]);
    let second = said(&mut b, &list, &p);
    let (kind, card, entries) = table_of(PERSISTENT, &second);
    let own = b.state.records.list.own.get(&second.push[pushed]).expect("the bind's own");
    assert_eq!((kind, card, &entries), (v1::BoundTableKind::OfTheBind, own.card(), &held(own)));
    assert!(own.card() != version.card() && entries != held(&version), "set right for the card");
    assert_eq!(table_of(TABLE, &second), (v1::BoundTableKind::Title, title as u32, vec![(1, late[0].to_vec())]), "the title's own memory, the entry the plan names");
    assert_eq!(second.own_tables, [u32::from(PERSISTENT)]);
    drop(session);
}
