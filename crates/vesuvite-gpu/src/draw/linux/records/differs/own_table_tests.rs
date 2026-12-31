use std::sync::Arc;
use std::sync::atomic::Ordering::SeqCst;

use vesuvite_gpu_abi::push_plan::{PushPlan, RootKind, Side, StagePlan, What, place_roots};

use super::super::super::facts;
use super::super::super::live_tests::{Bench, PERSISTENT, TABLE, in_memory, pipeline, structured, typed, want};
use super::super::super::report::{N, counted};
use super::*;
use crate::descriptor::cardrec::{TableNote, versions};
use crate::host::HostList;
use crate::pipeline::host::HostPipeline;
use crate::pipeline::interface::PipelineLayout;
use crate::tablefill::test_tables::{layout, persistent_table};

/// With the check of late packets on, which keeps a list's own tables where a test finds them.
fn alone(name: &str) -> bool {
    let child = |command: &mut std::process::Command| {
        command.env("VSV_PACKET_CHECK", "1");
    };
    crate::test_child::run_in_isolated_child_with("VSV_TEST_RECORDS_OWN_TABLE", &format!("draw::linux::records::differs::own_table::tests::{name}"), child)
}

/// Asked, wrong, cannot tell, cut.
fn counts() -> [u64; 4] {
    [ASKED.load(Relaxed), report::faulted(F::OwnDiffers), CANNOT_TELL.total(), CUT.load(Relaxed)]
}

fn not_asked(why: Why) -> u64 {
    NOT_ASKED[why as usize].load(Relaxed)
}

/// `record` with its memory at `card`, in `slot`.
fn at_place(mut record: Words, card: u64, slot: u32) -> Words {
    (record[0], record[1], record[WORD_SLOT]) = (card as u32, (card >> 32) as u32, slot);
    record
}

/// A bind that got a table of its own, and what the compare was given of it.
struct Made {
    b: Bench,
    p: HostPipeline,
    own: Vec<Words>,
    shorts: Vec<Short>,
    _list: HostList,
}

impl Made {
    /// `records` as a persistent table that the shader reads in memory, with constants up to each end in `checks`.
    fn of(mut b: Bench, records: Vec<Words>, checks: &[(u16, u32)]) -> Self {
        let count = records.len() as u16;
        let mut p = pipeline(1, checks.iter().map(|&(entry, end)| want(PERSISTENT, entry, What::Check { end })).collect(), Some(PERSISTENT));
        in_memory(&mut p, count.into());
        let table = b.table(&records);
        let entries: Vec<u32> = (0..count.into()).collect();
        persistent_table(layout(count, [&entries, &[], &[]]), table);
        let list = b.list();
        let version = versions::for_a_bind(records).expect("room");
        b.state.set_table(true, PERSISTENT.into(), table, TableNote::Version(version));
        b.bind(&list, &p);
        assert_eq!(counted(N::OwnTables), 1);
        let own = b.state.records.list.own.values().next().expect("kept for the check").records().to_vec();
        let shorts = b.state.records.bound[1].as_ref().expect("a bind").walked.short.to_vec();
        Self { b, p, own, shorts, _list: list }
    }

    fn compare_with(&self, own: &[Words], shorts: &[Short], faults: Faults, moved: u64) {
        let facts = facts::of(&self.p, self.p.layout.plan());
        let title = self.b.state.bound_table(true, PERSISTENT, facts.lens[usize::from(PERSISTENT)]).expect("a table");
        let seen = self.b.state.records.bound[1].as_ref().expect("a bind").seen;
        self.b.state.compare_own_table(&self.p.name, facts, &OwnTable { slot: PERSISTENT, title: &title, own, shorts, faults }, (seen.0 + moved, seen.1, seen.2));
    }

    fn compare(&self, own: &[Words]) {
        self.compare_with(own, &self.shorts, faults(), 0);
    }
}

const UNALIGNED: usize = 0;
const SLOTLESS: usize = 1;
const SHORT: usize = 2;
const NOTHING: usize = 3;
const PLACED: usize = 4;
const TYPED: usize = 5;

/// One entry of each kind that such a table sets right, and one that it leaves.
fn one_of_each() -> (Made, Arc<crate::shadow::Shadow>, u64) {
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    let copy = crate::shadow::find(at, 4096).expect("a copy");
    let unaligned = b.record(&structured(at, 1, 64));
    let slotless = at_place(b.record(&View::Constant(at + 256, 256)), copy.gpu(at + 256), UNMADE_SLOT);
    let short = b.record(&View::Constant(at + 512, 32));
    let placed = at_place(b.record(&View::Constant(at + 1024, 256)), copy.gpu(at + 1024), 7);
    let typed = b.record(&typed(at + 2048, 64));
    let made = Made::of(b, vec![unaligned, slotless, short, at_place(null(0), 0, NULL_SLOT), placed, typed], &[(1, 256), (2, 64), (3, 64), (4, 256)]);
    // The bind itself compared it, with its three slots of untyped memory still in an outbox.
    assert_eq!((counts(), CANNOT_TELL.of(Untold::Waits), made.b.rig.card.sent_all.load(SeqCst)), ([6, 0, 3, 0], 3, 0));
    at_bind::send_told();
    (made, copy, at)
}

#[test]
fn every_kind_of_entry_set_right_is_compared_and_none_is_a_false_alarm() {
    if !alone("every_kind_of_entry_set_right_is_compared_and_none_is_a_false_alarm") {
        return;
    }
    assert!(line().contains("own_differs=0 of 0 (none looked at) in tables=0 "), "{}", line());
    let (made, copy, at) = one_of_each();
    assert_eq!((counts(), WHYS.map(|why| not_asked(why.0))), ([6, 0, 3, 0], [0; WHYS.len()]));
    assert_eq!((address(&made.own[UNALIGNED]), made.own[UNALIGNED][WORD_SLOT] >> START_SHIFT), (copy.gpu(at + 4), (copy.gpu(at + 4) % 16) as u32));
    assert_ne!(address(&made.own[SHORT]), copy.gpu(at + 512), "a copy with zeros behind");
    assert_eq!(address(&made.own[NOTHING]), ZEROS.at);
    assert!(line().contains("own_differs=0 of 6 in tables=1 own_cut=0 cannot_tell=3 not_asked=0]"), "{}", line());
    // The table is found again and not made anew.
    let began = std::time::Instant::now();
    (0..50).for_each(|_| made.compare(&made.own));
    println!("a table of 6 entries compared: {} ns", began.elapsed().as_nanos() / 50);
    assert_eq!(counts(), [306, 0, 3, 0]);
}

#[test]
fn an_entry_set_wrong_is_a_difference() {
    if !alone("an_entry_set_wrong_is_a_difference") {
        return;
    }
    let (made, copy, at) = one_of_each();
    let [asked, ..] = counts();
    let mut times = 0;
    let mut wrong = |what: &str, entry: usize, change: &dyn Fn(&mut Words)| {
        let mut own = made.own.clone();
        change(&mut own[entry]);
        assert_ne!(own[entry], made.own[entry], "{what}");
        made.compare(&own);
        times += 1;
        assert_eq!(counts(), [asked + 6 * times, times, 3, 0], "{what}");
    };
    for entry in [UNALIGNED, SLOTLESS, SHORT, NOTHING, PLACED, TYPED] {
        wrong("another address", entry, &|own| own[WORD_ADDRESS] += 16);
        wrong("other bytes", entry, &|own| own[WORD_SIZE] ^= 16);
        wrong("another stride", entry, &|own| own[WORD_SHAPE] ^= 2);
        wrong("another view's name", entry, &|own| own[7] ^= 1 << 8);
    }
    for entry in [NOTHING, PLACED, TYPED] {
        wrong("another slot", entry, &|own| own[WORD_SLOT] ^= 64);
    }
    for entry in [UNALIGNED, SLOTLESS, SHORT, TYPED] {
        wrong("memory that is there made null", entry, &|own| *own = null(0));
        wrong("no slot", entry, &|own| own[WORD_SLOT] = NULL_SLOT);
    }
    wrong("the start in its descriptor left out", UNALIGNED, &|own| own[WORD_SLOT] &= SLOT_MASK);
    wrong("short constants without a copy", SHORT, &|own| *own = at_place(*own, copy.gpu(at + 512), own[WORD_SLOT]));
    wrong("zeros in place of short constants", SHORT, &|own| *own = at_place(*own, ZEROS.at, own[WORD_SLOT]));
    wrong("no zeros where nothing is", NOTHING, &|own| *own = at_place(*own, 0, NULL_SLOT));
    // Of a slot of the bind nobody knows whether its write was sent.
    let before = counts();
    let mut own = made.own.clone();
    [UNALIGNED, SLOTLESS, SHORT].iter().for_each(|&entry| own[entry][WORD_SLOT] ^= 64);
    made.compare(&own);
    assert_eq!((counts(), CANNOT_TELL.of(Untold::Waits)), ([before[0] + 6, before[1], 6, 0], 6));
    assert_eq!(made.b.rig.card.sent_all.load(SeqCst), 1, "the one of this test");
}

#[test]
fn a_table_that_ends_early_or_a_copy_too_short_for_one_stage_is_a_difference() {
    if !alone("a_table_that_ends_early_or_a_copy_too_short_for_one_stage_is_a_difference") {
        return;
    }
    let (made, ..) = one_of_each();
    let [asked, ..] = counts();
    made.compare(&made.own[..TYPED]);
    assert_eq!(counts(), [asked + 6, 1, 3, 0]);
    // The other stage reads further than the copy has zeros.
    let mut shorts = made.shorts.clone();
    let short = *shorts.iter().find(|short| usize::from(short.entry) == SHORT).expect("one short entry");
    shorts.insert(0, Short { end: 128, ..short });
    made.compare_with(&made.own, &shorts, faults(), 0);
    assert_eq!(counts(), [asked + 12, 2, 3, 0]);
}

/// The view and so its own end are the same for both; only what each stage reads behind it differs.
#[test]
fn a_draw_whose_stages_read_short_constants_to_two_ends_has_zeros_up_to_the_further_one() {
    if !alone("a_draw_whose_stages_read_short_constants_to_two_ends_has_zeros_up_to_the_further_one") {
        return;
    }
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    let record = b.record(&View::Constant(at, 32));
    for (n, [first, pixel]) in (1..).zip([[128, 64], [64, 128]]) {
        let roots = || place_roots([(TABLE, RootKind::Table)]).unwrap();
        let stage = |side, end| Some(StagePlan::seal(side, roots(), vec![want(TABLE, 0, What::Check { end })], None, 0).unwrap());
        let mut p = pipeline(n, vec![], None);
        p.layout = PipelineLayout(PushPlan::join(stage(Side::First, first), stage(Side::Pixel, pixel)).unwrap());
        p.compute = false;
        let list = b.list();
        let table = b.table(&[record]);
        b.state.set_table(false, TABLE.into(), table, TableNote::Nothing);
        assert!(b.state.bind(&list, &p, false));
        let ends: Vec<u32> = b.state.records.bound[0].as_ref().expect("a bind").walked.short.iter().map(|short| short.end).collect();
        assert_eq!(ends, [first, pixel], "both stages, in this order");
        let own = b.state.records.list.own.values().next().expect("kept for the check").records()[0];
        let bytes = [[0x3c; 32].as_slice(), &[0; 96]].concat();
        assert_eq!(b.backend.read_va(address(&own), 128), bytes, "the view's own bytes, then zeros");
        // Its bytes are right; the slot the bind made still waits in an outbox.
        assert_eq!((counts(), CANNOT_TELL.of(Untold::Waits)), ([n.into(), 0, n.into(), 0], n.into()));
    }
}

#[test]
fn what_nobody_can_tell_and_what_is_left_for_another_fault_have_counts_of_their_own() {
    if !alone("what_nobody_can_tell_and_what_is_left_for_another_fault_have_counts_of_their_own") {
        return;
    }
    let (made, copy, at) = one_of_each();
    let [asked, ..] = counts();
    let mut own = made.own.clone();
    own[PLACED][WORD_ADDRESS] += 16;
    made.compare_with(&own, &made.shorts, faults(), 1);
    assert_eq!(counts(), [asked + 6, 0, 4, 0], "memory moved since the walk");
    made.b.rig.card.cannot_tell.store(true, SeqCst);
    made.compare(&made.own);
    assert_eq!(counts(), [asked + 12, 0, 8, 0], "the set does not say what the four slots of the bind show");
    made.b.rig.card.cannot_tell.store(false, SeqCst);
    let before = faults();
    report::fault(F::ShortUncopied, &"a test", &"no copy");
    report::fault(F::NoSlot, &"a test", &"no slot");
    let mut own = made.own.clone();
    own[SHORT] = at_place(own[SHORT], copy.gpu(at + 512), own[SHORT][WORD_SLOT]);
    own[TYPED][WORD_SLOT] = NULL_SLOT;
    made.compare_with(&own, &made.shorts, before, 0);
    assert_eq!((counts(), not_asked(Why::Fault)), ([asked + 16, 0, 8, 0], 2));
}

#[test]
fn views_that_ended_are_not_asked() {
    if !alone("views_that_ended_are_not_asked") {
        return;
    }
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    let typed = b.record(&typed(at, 64));
    // No view is known under these keys.
    let mut placed = at_place(typed, crate::shadow::find(at, 64).expect("a copy").gpu(at), 7);
    placed[7] ^= 1 << 8;
    let mut homeless = typed;
    homeless[7] ^= 1 << 8;
    let made = Made::of(b, vec![typed, placed, homeless], &[]);
    assert_eq!((counts(), not_asked(Why::NoView), not_asked(Why::Fault)), ([1, 0, 0, 0], 1, 1));
    assert_eq!(made.own[2], null(0), "said by a count of its own");
}

/// Memory at its own address answers for a view's first byte, wherever the view ends.
#[test]
fn constants_cut_at_their_copys_end_are_counted_apart() {
    if !alone("constants_cut_at_their_copys_end_are_counted_apart") {
        return;
    }
    const AREA: vesuvite_gpu_abi::graphics_heap::TitleRange = vesuvite_gpu_abi::address_map::BUFFER_HEAP;
    let mut b = Bench::new();
    crate::fixed::insert_for_test(vesuvite_gpu_abi::BufferId::from_parts(0xf1, 1), AREA.at, AREA.at, 1 << 16);
    let record = b.record(&View::Constant(AREA.at + (1 << 16) - 32, 64));
    let made = Made::of(b, vec![record], &[]);
    assert_eq!((counts(), made.own[0][WORD_SIZE]), ([1, 0, 1, 1], 32));
    let mut own = made.own.clone();
    own[0][WORD_SIZE] = 64;
    made.compare(&own);
    assert_eq!(counts(), [2, 1, 1, 1], "bytes the card does not have");
}

#[test]
fn copies_that_the_card_makes_are_compared_too() {
    if !alone("copies_that_the_card_makes_are_compared_too") {
        return;
    }
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    let copy = crate::shadow::find(at, 4096).expect("a copy");
    let p = pipeline(1, vec![want(TABLE, 0, What::Check { end: 64 })], None);
    let list = b.list();
    let record = at_place(b.record(&View::Constant(at, 32)), copy.gpu(at), 7);
    for n in 1..4 {
        copy.gpu_writes(&list, at, 4096);
        b.set(TABLE, &[record]);
        b.bind(&list, &p);
        assert_eq!((counted(N::CopiedOnCard), counts()), (n, [n, 0, 0, 0]));
    }
}

#[test]
fn a_frame_pays_for_so_many_tables_and_the_rest_is_counted() {
    if !alone("a_frame_pays_for_so_many_tables_and_the_rest_is_counted") {
        return;
    }
    assert_eq!((0..100).filter(|_| due(5)).count() as u64, MOST_A_FRAME);
    assert_eq!((due(6), due(6)), (true, true));
    let (made, ..) = one_of_each();
    (0..MOST_A_FRAME + 9).for_each(|_| made.compare(&made.own));
    assert_eq!((TABLES.load(Relaxed), TABLES_LEFT.load(Relaxed)), (MOST_A_FRAME, 10));
    assert!(told().not_asked.contains(&("whole tables past the most of a frame", 10)));
}

/// Finding 20: the title has a narrower buffer over the viewed bytes, whose copy nobody made yet.
#[test]
fn a_look_at_a_table_makes_no_copy() {
    if !alone("a_look_at_a_table_makes_no_copy") {
        return;
    }
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    crate::shadow::find(at, 4096).expect("a copy");
    let records = vec![b.record(&structured(at, 256, 64)), b.record(&View::Constant(at + 2048, 256))];
    let made = Made::of(b, records, &[]);
    assert_eq!(counts(), [2, 0, 2, 0]);
    let inner = [at + 1024, at + 2048];
    inner.iter().for_each(|&inner| crate::shadow::register(inner as usize, inner, 256));
    let before = (stage::seq(), made.b.backend.next_buf.load(SeqCst));
    made.compare(&made.own);
    assert_eq!((counts(), CANNOT_TELL.of(Untold::Unmade)), ([4, 0, 4, 0], 2));
    assert!(inner.iter().all(|&inner| matches!(crate::shadow::peek(inner, 256), crate::shadow::Peeked::Unmade)));
    assert_eq!((stage::seq(), made.b.backend.next_buf.load(SeqCst), made.b.rig.card.sent_all.load(SeqCst)), (before.0, before.1, 0));
}
