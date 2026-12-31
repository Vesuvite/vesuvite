use vesuvite_gpu_abi::push_plan::{Side, StagePlan, Wanted, place_roots};
use vesuvite_gpu_abi::view_record::{ZEROS, null};

use super::super::super::facts::{self, InMemory};
use super::super::super::live_tests::{Bench, PERSISTENT, TABLE, on, pipeline, structured, typed, want};
use super::super::super::report::faulted;
use super::super::{Compared, compare};
use super::*;
use crate::host::HostList;
use crate::pipeline::host::HostPipeline;

fn alone(name: &str) -> bool {
    crate::test_child::run_in_isolated_child_with("VSV_TEST_RECORDS_WORDS", &format!("draw::linux::records::differs::words::tests::{name}"), |_| ())
}

/// Asked, wrong, cannot tell.
fn counts() -> [u64; 3] {
    [ASKED.load(Relaxed), faulted(F::PushWordDiffers), CANNOT_TELL.total()]
}

fn not_asked() -> Vec<(Why, u64)> {
    WHYS.iter().map(|why| (why.0, NOT_ASKED[why.0 as usize].load(Relaxed))).filter(|why| why.1 != 0).collect()
}

/// What [`counts`] gains by a look at the last bind of `p`, once `change` had its push data.
fn look(b: &mut Bench, p: &HostPipeline, change: impl FnOnce(&mut Bound)) -> [u64; 3] {
    let mut bound = b.state.records.bound[1].take().expect("a bind");
    let (before, push) = (counts(), bound.walked.push);
    change(&mut bound);
    b.state.compare_words(&p.name, p.samples, p.layout.plan(), facts::of(p, p.layout.plan()), true, &bound, false);
    bound.walked.push = push;
    b.state.records.bound[1] = Some(bound);
    let after = counts();
    std::array::from_fn(|n| after[n] - before[n])
}

fn binds(b: &mut Bench, list: &HostList, p: &HostPipeline) {
    assert!(b.state.bind(list, p, true));
}

/// Each word pushed for `p`, changed by a bit, is one wrong value; as it is, there are `values` and none is wrong.
fn every_word_counts(b: &mut Bench, p: &HostPipeline, values: u64) {
    assert_eq!(look(b, p, |_| ()), [values, 0, 0], "{:?} {:?}", not_asked(), b.state.records.bound[1].as_ref().map(|bound| bound.walked.push));
    let end = b.state.records.bound[1].as_ref().expect("a bind").walked.first.end;
    for at in 0..usize::from(end) {
        assert_eq!(look(b, p, |bound| bound.walked.push[at] ^= 1), [values, 1, 0], "word {at} of {end}");
    }
}

fn all_of(entry: u16) -> Vec<Wanted> {
    [What::Slot, What::Constant { end: 256 }, What::Records, What::TitleAddress, What::CardAddress].map(|what| want(TABLE, entry, what)).to_vec()
}

/// The record of `view`, as one that names its place in a copy and slot 7.
fn named(b: &mut Bench, view: &View, at: u64) -> Words {
    let card = crate::shadow::find(at, 256).expect("a copy").gpu(at);
    let mut record = b.record(view);
    (record[0], record[1], record[WORD_SLOT]) = (card as u32, (card >> 32) as u32, ((card % DESCRIPTOR_ALIGN) as u32) << START_SHIFT | 7);
    record
}

/// The three words of the host's, the roots (a table, two constants, a table that is not set) and all a plan can ask of an entry.
#[test]
fn a_bit_in_any_word_is_found_whether_the_record_says_it_or_the_bind_found_it() {
    if !alone("a_bit_in_any_word_is_found_whether_the_record_says_it_or_the_bind_found_it") {
        return;
    }
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    let p = pipeline(1, all_of(0), None);
    let list = b.list();
    b.state.set_constants(true, 1, &[5], 0);
    let views = [View::Constant(at, 256), typed(at + 256, 64), structured(at + 512, 1, 64)];
    for view in views {
        let start = memory_of(&view).expect("memory").0;
        for record in [named(&mut b, &view, start), b.record(&view)] {
            b.set(TABLE, &[record]);
            binds(&mut b, &list, &p);
            every_word_counts(&mut b, &p, 11);
        }
    }
    for nothing in [null(3), [0; 8]] {
        b.set(TABLE, &[nothing]);
        binds(&mut b, &list, &p);
        every_word_counts(&mut b, &p, 11);
    }
    assert_eq!(not_asked(), []);
}

/// The title's bytes are copied with zeros behind; what the card copies has no note.
#[test]
fn short_constants_are_the_lists_copy() {
    if !alone("short_constants_are_the_lists_copy") {
        return;
    }
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    let p = pipeline(1, vec![want(TABLE, 0, What::Constant { end: 256 })], None);
    let list = b.list();
    for record in [named(&mut b, &View::Constant(at, 32), at), b.record(&View::Constant(at + 256, 32)), b.record(&View::Constant(at + 516, 32))] {
        b.set(TABLE, &[record]);
        binds(&mut b, &list, &p);
        every_word_counts(&mut b, &p, 7);
    }
    assert_eq!(not_asked(), []);
    let copy = crate::shadow::find(at, 4096).expect("a copy");
    let next = b.list();
    copy.gpu_writes(&next, at, 4096);
    let record = named(&mut b, &View::Constant(at, 32), at);
    b.set(TABLE, &[record]);
    binds(&mut b, &next, &p);
    assert_eq!((look(&mut b, &p, |_| ()), not_asked()), ([6, 0, 0], vec![(Why::Copied, 1)]));
}

#[test]
fn a_table_of_the_binds_own_is_named_exactly_where_one_is_due() {
    if !alone("a_table_of_the_binds_own_is_named_exactly_where_one_is_due") {
        return;
    }
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    let p = pipeline(1, vec![want(TABLE, 0, What::Check { end: 256 })], None);
    let made = facts::make(&p, p.layout.plan());
    facts::known_for_test(&p, Facts { in_memory: vec![InMemory { slot: TABLE, entry: 0, pixel: false }], lens: vec![1].into(), read: vec![(TABLE, 0)], ..made });
    let list = b.list();
    let word = usize::from(p.layout.plan().first.as_ref().expect("compute").roots[0].at);
    let whole = named(&mut b, &View::Constant(at, 256), at);
    let short = named(&mut b, &View::Constant(at + 256, 32), at + 256);
    let homeless = b.record(&View::Constant(at + 512, 256));
    for (record, own) in [(whole, false), (short, true), (homeless, true)] {
        let title = b.set(TABLE, &[record]);
        binds(&mut b, &list, &p);
        let pushed = b.state.records.bound[1].as_ref().expect("a bind").walked.push[word];
        assert_eq!(pushed != title as u32, own);
        every_word_counts(&mut b, &p, 6);
        if own {
            assert_eq!(look(&mut b, &p, |bound| bound.walked.push[word] = title as u32), [6, 1, 0], "the title's table where the bind made its own");
        }
    }
}

#[test]
fn a_root_view_is_where_the_card_has_the_titles_memory() {
    if !alone("a_root_view_is_where_the_card_has_the_titles_memory") {
        return;
    }
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    let p = on(1, StagePlan::seal(Side::Compute, place_roots([(0, RootKind::View)]).unwrap(), vec![], None, 0).unwrap());
    let list = b.list();
    for (address, card) in [(at + 16, crate::shadow::find(at, 4096).expect("a copy").gpu(at + 16)), (0, ZEROS.at)] {
        b.state.set_view(true, 0, address, 0);
        binds(&mut b, &list, &p);
        let push = b.state.records.bound[1].as_ref().expect("a bind").walked.push;
        assert_eq!(u64::from(push[5]) << 32 | u64::from(push[4]), card);
        every_word_counts(&mut b, &p, 4);
    }
}

#[test]
fn what_nobody_can_tell_is_neither_right_nor_wrong() {
    if !alone("what_nobody_can_tell_is_neither_right_nor_wrong") {
        return;
    }
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    let p = pipeline(1, vec![want(TABLE, 0, What::Slot)], None);
    let list = b.list();
    let record = b.record(&View::Constant(at, 256));
    b.set(TABLE, &[record]);
    binds(&mut b, &list, &p);
    assert_eq!(look(&mut b, &p, |_| ()), [7, 0, 0]);
    b.rig.card.cannot_tell.store(true, std::sync::atomic::Ordering::SeqCst);
    assert_eq!(look(&mut b, &p, |_| ()), [7, 0, 1], "a slot the set has no answer for");
    b.rig.card.cannot_tell.store(false, std::sync::atomic::Ordering::SeqCst);
    // The bind left it null and counted why.
    let slot = usize::from(p.layout.plan().first.as_ref().expect("compute").words[0].at);
    assert_eq!((look(&mut b, &p, |bound| bound.walked.push[slot] = 0), not_asked()), ([6, 0, 0], vec![(Why::Null, 1)]));
    // A word that is not pushed is wrong whatever it holds.
    assert_eq!(look(&mut b, &p, |bound| bound.walked.first.end = slot as u8), [7, 1, 0]);
    let end = b.state.records.bound[1].as_ref().expect("a bind").walked.pixel.start;
    look(&mut b, &p, |bound| bound.walked.first.end = end.min(slot as u8 + 1));
    b.state.records.bound[1].as_mut().expect("a bind").masked = vec![TABLE];
    assert_eq!((look(&mut b, &p, |_| ()), not_asked()), ([6, 0, 0], vec![(Why::Null, 1), (Why::Unnamed, 1)]));
    b.state.records.bound[1].as_mut().expect("a bind").masked.clear();
    // Memory that moved since the walk.
    stage::changed(0x7_0000_0000, 0x7_0000_1000);
    assert_eq!(look(&mut b, &p, |bound| bound.walked.push[4] ^= 1), [7, 0, 1]);
}

#[test]
fn images_go_by_their_record_and_ray_structures_by_their_own_compare() {
    if !alone("images_go_by_their_record_and_ray_structures_by_their_own_compare") {
        return;
    }
    let mut b = Bench::new();
    crate::rt::stand::rays();
    crate::rt::stand::build(0x5_8500_0000, false);
    let mut words = [0; 10];
    (words[1], words[4], words[5]) = (11, 0x8500_0000, 5);
    let structure = b.record(&View::Shader(0, Some(words)));
    let (refill, view) = crate::texevents::TestRefill::unsent(0x5_C100_0000, 0x5_BFF0_0000, vesuvite_gpu_abi::ImageId::from_parts(1, 1));
    refill.hosted().set_sent(1);
    std::mem::forget(refill);
    let image = b.record(&view);
    let p = pipeline(1, vec![want(TABLE, 0, What::Slot), want(TABLE, 0, What::Records), want(TABLE, 0, What::TitleAddress)], None);
    let list = b.list();
    b.set(TABLE, &[image]);
    binds(&mut b, &list, &p);
    let slot = usize::from(p.layout.plan().first.as_ref().expect("compute").words[0].at);
    assert_ne!(b.state.records.bound[1].as_ref().expect("a bind").walked.push[slot], 0);
    every_word_counts(&mut b, &p, 9);
    b.set(TABLE, &[structure]);
    binds(&mut b, &list, &p);
    assert_eq!((look(&mut b, &p, |_| ()), not_asked()), ([8, 0, 0], vec![(Why::Structure, 1)]));
}

/// One in 1,024 walks of itself, its persistent table that is not there and all.
#[test]
fn the_standing_compare_looks_at_the_words() {
    if !alone("the_standing_compare_looks_at_the_words") {
        return;
    }
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    let p = pipeline(1, all_of(0), None);
    let list = b.list();
    let record = named(&mut b, &View::Constant(at, 256), at);
    for _ in 0..crate::shader_interface::compared_one_in() {
        assert_eq!(counts(), [0; 3]);
        b.state.set_table(true, PERSISTENT.into(), 0, crate::descriptor::cardrec::TableNote::Nothing);
        b.set(TABLE, &[record]);
        binds(&mut b, &list, &p);
    }
    assert_eq!((counts(), not_asked()), ([11, 0, 0], vec![]));
}

/// Finding 20: the title has a narrower buffer over the viewed bytes, whose copy nobody made yet. A look that made it would have every other record of these bytes name it.
#[test]
fn a_look_makes_no_copy_and_queues_nothing() {
    use crate::shadow::{Peeked, ShadowOpBatch, peek};
    if !alone("a_look_makes_no_copy_and_queues_nothing") {
        return;
    }
    crate::test_pages::faults_are_handled();
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    let copy = crate::shadow::find(at, 4096).expect("a copy");
    let inner = at + 1024;
    let whole = pipeline(1, all_of(0), None);
    let root = on(2, StagePlan::seal(Side::Compute, place_roots([(0, RootKind::View)]).unwrap(), vec![], None, 0).unwrap());
    let list = b.list();
    // By a buffer that holds the bytes, by the bytes themselves, and constants.
    let views = [structured(at, 256, 64), typed(inner, 64), View::Constant(inner, 256)];
    let mut bound = Vec::new();
    for view in &views {
        for record in [named(&mut b, view, inner), b.record(view)] {
            b.set(TABLE, &[record]);
            binds(&mut b, &list, &whole);
            assert_eq!(look(&mut b, &whole, |_| ()), [11, 0, 0]);
            bound.push((record, b.state.records.bound[1].take().expect("a bind")));
        }
    }
    b.state.set_view(true, 0, inner, 0);
    binds(&mut b, &list, &root);
    ShadowOpBatch::take(1).abandon("a test's own", false);
    crate::shadow::register(inner as usize, inner, 256);
    let before = (stage::seq(), b.backend.next_buf.load(Relaxed));
    let nothing_made = |b: &Bench, what: &str| {
        assert!(matches!(peek(inner, 256), Peeked::Unmade), "{what}");
        assert_eq!((stage::seq(), b.backend.next_buf.load(Relaxed)), before, "{what}");
    };
    assert_eq!(look(&mut b, &root, |_| ()), [4, 0, 1]);
    nothing_made(&b, "a root view");
    for (n, (record, was)) in bound.into_iter().enumerate() {
        let title = b.set(TABLE, &[record]);
        b.state.records.bound[1] = Some(was);
        let [_, wrong, untold] = look(&mut b, &whole, |bound| {
            bound.walked.push[4] = title as u32;
        });
        // Constants whose record says it all need no copy.
        assert!(wrong == 0 && (untold > 0 || n == 4), "{n}: {untold}");
        nothing_made(&b, "pushed words");
        let said = compare(&record, 0);
        assert_eq!(matches!(said, Compared::Untold(Untold::Unmade)), [2, 4].contains(&n), "{n}: {said:?}");
        super::super::in_set::ask("a test", 0, &[(0, record, said)]);
        nothing_made(&b, "the books and the set");
    }
    // The heap's views too, behind a walk whose program picks.
    let picked = [2, 0].map(|view| named(&mut b, &views[view], at));
    let table = b.table(&picked.map(|record| {
        let card = copy.gpu(inner);
        [card as u32, (card >> 32) as u32, record[2], record[3], record[4], record[5], record[6], record[7]]
    }));
    super::super::NEXT.store(((table - vesuvite_gpu_abi::graphics_heap::HELD.at) / 32) as u32, Relaxed);
    list.note_compares_picks(0);
    super::super::compare_picked(&[&list]);
    assert!(super::super::PICKED_UNTOLD.of(Untold::Unmade) > 0);
    nothing_made(&b, "picked views");
    let queued = ShadowOpBatch::take(2);
    assert!(queued.is_empty(), "an upload is queued");
    queued.abandon("a test's own", false);
}

/// The outboxes of the final set go once in a compared walk, ahead of the first question, and never in another.
#[test]
fn a_compared_walk_sends_what_waits_once() {
    if !alone("a_compared_walk_sends_what_waits_once") {
        return;
    }
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    let list = b.list();
    let constants = |n: u64| View::Constant(at + 256 * n, 256);
    let card = crate::shadow::find(at, 4096).expect("a copy").gpu(at);
    let slot = at_bind::slot_at_bind(&constants(0), card, 256).expect("a slot");
    let mut placed = b.record(&constants(0));
    (placed[0], placed[1], placed[WORD_SLOT]) = (card as u32, (card >> 32) as u32, slot);
    let homeless = [b.record(&constants(1)), b.record(&constants(2))];
    let p = pipeline(1, (0..3).map(|entry| want(TABLE, entry, What::Slot)).collect(), None);
    let sent = |b: &Bench| b.rig.card.sent_all.load(std::sync::atomic::Ordering::SeqCst);
    for (turn, records) in [[placed, homeless[0], homeless[1]], [null(1), homeless[0], homeless[1]], [null(1); 3]].into_iter().enumerate() {
        let before = sent(&b);
        for n in 0..crate::shader_interface::compared_one_in() {
            assert_eq!(sent(&b), before, "walk {n} of turn {turn}");
            b.set(TABLE, &records);
            binds(&mut b, &list, &p);
        }
        assert_eq!(sent(&b) - before, u32::from(turn != 2), "turn {turn}");
    }
    assert_eq!((counts(), faulted(F::SetShowsOther)), ([27, 0, 0], 0));
}
