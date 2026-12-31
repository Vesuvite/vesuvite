//! Unit tests for view-heap buffer-copy tracking (`cardrec/buffers.rs`) across every place lifecycle transition.

use std::collections::BTreeSet;
use std::sync::atomic::Ordering::SeqCst;

use vesuvite_gpu_abi::address_map::{ALIAS_POOL, PIECES};
use vesuvite_gpu_abi::BufferId;

use super::*;
use crate::descriptor::cardrec::numbers::Numbers;
use crate::descriptor::cardrec::places::{PLACE_BYTES, Places, Words};
use crate::descriptor::cardrec::record::shows;
use crate::descriptor::cardrec::slots::{Class, Hands};
use crate::descriptor::cardrec::test_rig::{PLACES, Rig};
use crate::descriptor::cardrec::write::key_in;
use crate::descriptor::stripes::{read_words, store_view};
use crate::descriptor::{View, key_for};
use crate::fixed::{CardAt, HeapName};

/// 4 MiB aligned coherent-heap addresses reserved for `buffers_tests` (`< 128 GiB`).
const WIN_BASE: u64 = 0x08_0000_0000;
const WIN: u64 = 4 << 20;
/// Non-moving (`!may_go`) addresses in `ALIAS_POOL` (`< 128 GiB`).
const ALIAS_BASE: u64 = ALIAS_POOL.at + (256 << 20);
/// `HeapName::Pieces` addresses (`picked_later == false`, `< 128 GiB`).
const PIECES_BASE: u64 = PIECES.at + (256 << 20);
/// Copy card addresses (`< 128 GiB`).
const COPY_CARD: u64 = 0x10_4000_0000;
const ALIAS_COPY_CARD: u64 = ALIAS_POOL.at + (320 << 20);

fn placed(unordered: bool, at: u64) -> View {
    let mut resource = [0u32; 14];
    (resource[0], resource[4]) = (1, 0x1_0000);
    let mut desc = [0u32; 16];
    let words = if unordered { [39, 1, 0, 0, 16, 0, 0, 0, 1, 0] } else { [39, 1, 0x1688, 0, 0, 0, 16, 0, 1, 0] };
    desc[..10].copy_from_slice(&words);
    (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
    View::Placed(unordered, resource, desc)
}

fn srv(at: u64) -> View {
    placed(false, at)
}

fn uav(at: u64) -> View {
    placed(true, at)
}

fn texture() -> View {
    let mut resource = [0u32; 14];
    (resource[0], resource[4], resource[6], resource[7], resource[8]) = (3, 64, 64, 1 << 16 | 1, 28);
    let mut desc = [0u32; 16];
    (desc[0], desc[1], desc[2], desc[5], desc[10], desc[11]) = (28, 4, 0x1688, 1, 0x5200_0000, 5);
    View::Placed(false, resource, desc)
}

fn structure_view(at: u64) -> View {
    let mut words = [0u32; 10];
    (words[1], words[4], words[5]) = (11, at as u32, (at >> 32) as u32);
    View::Shader(0, Some(words))
}

fn ids<const N: usize>(list: [u64; N]) -> BTreeSet<u64> {
    BTreeSet::from(list)
}

fn cpu_memory(count: u32) -> u64 {
    #[repr(align(64))]
    #[derive(Clone, Copy)]
    struct Line(#[allow(dead_code)] [Words; 2]);
    Box::leak(vec![Line([[0; 8]; 2]); count.div_ceil(2) as usize].into_boxed_slice()).as_ptr() as u64
}

fn write_at(rig: &Rig, handle: u64, view: &View) {
    rig.all.view(handle, view, shows(view), key_for(view), |store| store());
}

fn fixed_range(buf_id: u32, at: u64) -> Arc<Shadow> {
    crate::fixed::insert_for_test(BufferId::from_parts(buf_id, 1), at, at, 1 << 16);
    crate::fixed::answer(at).expect("fixed test range")
}

thread_local! {
    /// Copies this thread looked for with no place taken, and with one.
    static RESOLVED: std::cell::Cell<[u32; 2]> = const { std::cell::Cell::new([0; 2]) };
}

pub(super) fn note_resolved(with_a_place: bool) {
    RESOLVED.with(|resolved| {
        let mut now = resolved.get();
        now[usize::from(with_a_place)] += 1;
        resolved.set(now);
    });
}

/// Making a copy, or the wait for the table of copies, may take milliseconds: whoever else wants the place would wait as long.
#[test]
fn no_copy_is_looked_for_while_a_place_is_taken() {
    // Alone in its process: another test's memory that moves is a reason to look again inside.
    let name = format!("{}::no_copy_is_looked_for_while_a_place_is_taken", module_path!().split_once("::").unwrap().1);
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_PLACE_HELD", &name, |_| ()) {
        return;
    }
    let rig = Rig::new();
    let (copy_at, uav_at) = (WIN_BASE, ALIAS_BASE);
    // The copy lies where the records' answers say.
    crate::fixed::insert_for_test(BufferId::from_parts(0x4b91, 1), COPY_CARD, copy_at, 1 << 16);
    let copy_s = crate::fixed::answer(copy_at).expect("fixed test range");
    let uav_s = fixed_range(0x4b90, uav_at);
    let step = |what: &str, looks: bool, run: &dyn Fn()| {
        RESOLVED.set([0; 2]);
        run();
        let [free, held] = RESOLVED.get();
        assert_eq!((free > 0, held), (looks, 0), "{what}: {free} looks with no place, {held} with one");
    };
    step("a view that writes final memory", true, &|| rig.write(1, &uav(uav_at)));
    step("one that reads it", false, &|| rig.write(2, &srv(uav_at)));
    // From here on, and all above it.
    *rig.card.odd.lock().unwrap() = Some((copy_at, CardAt::Copy(COPY_CARD)));
    step("a view of a copy", true, &|| rig.write(0, &srv(copy_at)));
    step("the same again", true, &|| rig.write(0, &srv(copy_at)));
    step("a copy of a view whose memory may go", true, &|| rig.copy(0, 3));
    step("memory that moved", true, &|| {
        rig.all.unmoved.tell(copy_at, copy_at + WIN);
        rig.submit();
    });
    assert_eq!([0, 1, 3].map(|place| rig.all.buffer_copy_at(place).map(|copy| copy.id())), [Some(copy_s.id()), Some(uav_s.id()), Some(copy_s.id())]);
    assert!(rig.all.buffer_copy_at(2).is_none());

    // The range of its copy is told of between the look and the write: looked for anew, the place taken.
    let before = RESOLVED_INSIDE.get();
    let view = srv(copy_at);
    let ready = rig.all.ready(4, &view, &shows(&view), key_for(&view)).expect("a copy");
    let shown = |view: &View| match shows(view) {
        Shows::Memory(shown) => shown,
        other => panic!("{other:?}"),
    };
    let card = COPY_CARD;
    assert_eq!(rig.all.copy_for(Some(&ready), key_for(&view), &view, shown(&view), card).unwrap().id(), copy_s.id());
    assert_eq!(RESOLVED_INSIDE.get(), before);
    assert!(rig.all.copy_for(Some(&ready), key_for(&view), &view, shown(&view), card + 4096).is_some());
    assert_eq!(RESOLVED_INSIDE.get(), before + 1, "the record names another copy than the look");
    crate::descriptor::cardrec::memory_moved(copy_at, copy_at + 4096);
    assert_eq!(rig.all.copy_for(Some(&ready), key_for(&view), &view, shown(&view), card).unwrap().id(), copy_s.id());
    let other = uav(copy_at);
    assert!(rig.all.copy_for(Some(&ready), key_for(&other), &other, shown(&other), card).is_some());
    assert_eq!(RESOLVED_INSIDE.get(), before + 3);
}

/// A list reads the set with its lock let go. What is not written any more must not be declared written: the copy's object would leave its upload class for good. What joined needs its refresh in time.
#[test]
fn a_set_that_changes_while_a_list_reads_it_is_read_again() {
    use crate::descriptor::cardrec::test_rig::stops::{Stop, hold_at};
    let rig = &Rig::new();
    let (read_at, joins_at) = (WIN_BASE + 9 * WIN, WIN_BASE + 10 * WIN);
    let (copy, joins) = (crate::shadow::loose_window_for_test(read_at, WIN), crate::shadow::loose_window_for_test(joins_at, WIN));
    *rig.card.odd.lock().unwrap() = Some((read_at, CardAt::Copy(COPY_CARD)));
    rig.write(0, &uav(read_at));
    rig.write(1, &srv(read_at));
    let ids_of = |copies: &[Arc<Shadow>]| copies.iter().map(|copy| copy.id()).collect::<BTreeSet<_>>();
    let gate = crate::descriptor::test_gate::TestGate::new();
    std::thread::scope(|scope| {
        let list = scope.spawn(|| {
            hold_at(Stop::SetRead, None, &gate);
            rig.all.buffers.claim(7, true)
        });
        gate.wait_paused();
        // The last view that writes it goes, one that reads it stays.
        rig.write(0, &View::Shader(0, None));
        rig.write(2, &srv(joins_at));
        gate.resume();
        let (claim, set, entered, generation) = list.join().unwrap();
        let set = set.unwrap();
        assert_eq!((claim, entered), (Claim::Full, true));
        assert_eq!((ids_of(&set.uavs), ids_of(&set.all_refresh)), (ids([]), ids([copy.id(), joins.id()])));
        assert!(!rig.all.buffers.marks.stands(generation), "a copy joined: the list comes again");
    });
    let (claim, set, ..) = rig.all.buffers.claim(7, true);
    assert_eq!((claim, ids_of(&set.unwrap().all_refresh)), (Claim::Full, ids([copy.id(), joins.id()])));
}

/// A maker makes the copy findable and gives its address before it tells of the range: a view written in between names it in its record, so the lists must be told of this copy and of no older answer.
#[test]
fn a_copy_that_is_there_before_it_is_told_of_is_the_one_a_view_written_then_names() {
    let name = format!("{}::a_copy_that_is_there_before_it_is_told_of_is_the_one_a_view_written_then_names", module_path!().split_once("::").unwrap().1);
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_COPY_UNTOLD", &name, |_| ()) {
        return;
    }
    use crate::descriptor::cardrec::test_rig::stops::{Stop, hold_at};
    let rig = &Rig::new();
    let at = WIN_BASE;
    *rig.card.odd.lock().unwrap() = Some((at, CardAt::NotMoved(HeapName::Coherent)));
    for (place, views) in [(0, srv(at)), (1, uav(at + WIN))] {
        let window = at + u64::from(place) * WIN;
        let gate = crate::descriptor::test_gate::TestGate::new();
        std::thread::scope(|scope| {
            let writer = scope.spawn(|| {
                hold_at(Stop::CopyLooked, None, &gate);
                rig.write(place, &views);
            });
            gate.wait_paused();
            // Published, with not a word of it.
            let told = crate::descriptor::cardrec::moves_told();
            let copy = crate::shadow::loose_window_for_test(window, WIN);
            *rig.card.odd.lock().unwrap() = Some((window, CardAt::Copy(COPY_CARD)));
            assert_eq!(crate::descriptor::cardrec::moves_told(), told);
            gate.resume();
            writer.join().unwrap();
            assert_eq!(rig.all.buffer_copy_at(place).map(|named| named.id()), Some(copy.id()), "place {place}");
        });
        *rig.card.odd.lock().unwrap() = Some((at, CardAt::NotMoved(HeapName::Coherent)));
    }
    let (first, second) = (rig.all.buffer_copy_at(0).unwrap().id(), rig.all.buffer_copy_at(1).unwrap().id());
    let snapshot = rig.all.buffer_copies_snapshot();
    assert_eq!((snapshot.refresh_ids, snapshot.uav_ids), (ids([first, second]), ids([second])), "and what the second writes is declared");
}

#[test]
fn final_and_copy_views_track_only_actionable_copies() {
    let rig = Rig::new();
    let final_at = ALIAS_BASE;
    let copy_at = WIN_BASE;
    let held_copy_at = ALIAS_BASE + (1 << 20);

    let fixed_s = fixed_range(0x4b10, final_at);
    let mirrored_s = crate::shadow::loose_window_for_test(copy_at, WIN);
    let held_copy_s = fixed_range(0x4b11, held_copy_at);
    assert!(fixed_s.only_held() && held_copy_s.only_held() && !mirrored_s.only_held());

    // Read-only CardAt::Final views must neither insert into buffers nor appear in snapshots.
    rig.write(0, &srv(final_at));
    rig.write(1, &View::Constant(final_at, 256));
    assert_eq!(rig.all.buffer_copies_snapshot(), BufferCopySets::default());
    assert_eq!(rig.all.buffers.tracked_places(), 0);
    rig.all.buffers.assert_consistent();

    // CardAt::Final UAV must appear in uav_ids, never refresh_ids (only_held).
    rig.write(2, &uav(final_at));
    let snap = rig.all.buffer_copies_snapshot();
    assert_eq!(snap.refresh_ids, ids([]), "only_held UAV must not enter refresh_ids");
    assert_eq!(snap.uav_ids, ids([fixed_s.id()]), "CardAt::Final UAV must enter uav_ids");
    rig.all.buffers.assert_consistent();

    // CardAt::Copy SRV on a !only_held shadow must enter refresh_ids (not uav_ids).
    *rig.card.odd.lock().unwrap() = Some((copy_at, CardAt::Copy(COPY_CARD)));
    rig.write(3, &srv(copy_at));
    let snap = rig.all.buffer_copies_snapshot();
    assert_eq!(snap.refresh_ids, ids([mirrored_s.id()]), "CardAt::Copy SRV must enter refresh_ids");
    assert_eq!(snap.uav_ids, ids([fixed_s.id()]));

    // CardAt::Copy Constant on !only_held shadow also tracks the copy.
    rig.write(4, &View::Constant(copy_at + 256, 256));
    rig.write(3, &View::Shader(0, None));
    assert_eq!(rig.all.buffer_copies_snapshot().refresh_ids, ids([mirrored_s.id()]));

    // CardAt::Copy UAV on !only_held shadow enters both refresh_ids and uav_ids.
    rig.write(5, &uav(copy_at));
    let snap = rig.all.buffer_copies_snapshot();
    assert_eq!(snap.refresh_ids, ids([mirrored_s.id()]));
    assert_eq!(snap.uav_ids, ids([fixed_s.id(), mirrored_s.id()]));

    // CardAt::Copy SRV on an only_held shadow is tracked internally but absent from refresh_ids and uav_ids.
    *rig.card.odd.lock().unwrap() = Some((held_copy_at, CardAt::Copy(COPY_CARD + (1 << 20))));
    let before_places = rig.all.buffers.tracked_places();
    rig.write(6, &srv(held_copy_at));
    assert_eq!(rig.all.buffers.tracked_places(), before_places + 1);
    assert_eq!(rig.all.buffer_copies_snapshot(), snap);

    // Resource-backed (non-placed) SRV and UAV resolve through buffer_copy.
    let res = crate::resource::test_buffer_at(copy_at + 0x1000, 4096) as usize;
    crate::shadow::unregister(res, copy_at + 0x1000);
    let res_srv = View::Shader(res, Some([39, 1, 0x1688, 0, 0, 0, 16, 0, 1, 0]));
    let res_uav = View::Unordered(res, 0, Some([39, 1, 0, 0, 16, 0, 0, 0, 1, 0]));
    *rig.card.odd.lock().unwrap() = Some((copy_at, CardAt::Copy(COPY_CARD)));
    rig.write(4, &View::Shader(0, None));
    rig.write(5, &View::Shader(0, None));
    rig.write(7, &res_srv);
    assert_eq!(rig.all.buffer_copies_snapshot().refresh_ids, ids([mirrored_s.id()]));
    assert_eq!(rig.all.buffer_copies_snapshot().uav_ids, ids([fixed_s.id()]));
    rig.write(7, &res_uav);
    assert_eq!(rig.all.buffer_copies_snapshot().uav_ids, ids([fixed_s.id(), mirrored_s.id()]));

    // Zero-length shadow is ignored and clears any previous entry on that place.
    let zero = crate::shadow::window_for_test(WIN_BASE + 15 * WIN, 0);
    assert_eq!(zero.span().1, 0);
    drop(rig.all.buffers.set(7, zero, true));
    assert_eq!(rig.all.buffer_copies_snapshot().uav_ids, ids([fixed_s.id()]));
    assert_eq!(rig.all.buffer_copies_snapshot().refresh_ids, ids([]));
    rig.all.buffers.assert_consistent();

    crate::descriptor::forget(res);
    rig.all_given_back();
    assert_eq!(rig.all.buffers.tracked_places(), 0);
    rig.all.buffers.assert_consistent();
    assert!(crate::fixed::release(final_at));
    assert!(crate::fixed::release(held_copy_at));
}

#[test]
fn copy_propagates_buffer_copies_across_fast_and_slow_paths() {
    let rig = Rig::new();
    let alias_at = ALIAS_BASE + (2 << 20);
    let copy_at = WIN_BASE + WIN;
    let slow_at = WIN_BASE + 2 * WIN;

    let alias_s = fixed_range(0x4b20, alias_at);
    let copy_s = crate::shadow::loose_window_for_test(copy_at, WIN);
    let slow_s = crate::shadow::loose_window_for_test(slow_at, WIN);

    // 1. Fast copy (view heap -> view heap, !may_go) propagates CardAt::Final UAV.
    let uav_alias = uav(alias_at);
    rig.write(0, &uav_alias);
    let slot0 = rig.slot(0, &uav_alias, alias_at);
    rig.copy(0, 1);
    assert_eq!(rig.slot(1, &uav_alias, alias_at), slot0, "must stay on fast copy path sharing slot");
    rig.write(0, &View::Shader(0, None));
    assert_eq!(rig.all.buffer_copies_snapshot().uav_ids, ids([alias_s.id()]), "fast copy target must retain UAV");
    rig.copy(1, 1);
    assert_eq!(rig.all.buffer_copies_snapshot().uav_ids, ids([alias_s.id()]), "self-copy keeps entry");
    rig.write(1, &View::Shader(0, None));
    assert!(rig.all.buffer_copies_snapshot().uav_ids.is_empty());

    // 2. Fast copy (view heap -> view heap, !may_go card address) propagates CardAt::Copy SRV.
    *rig.card.odd.lock().unwrap() = Some((copy_at, CardAt::Copy(ALIAS_COPY_CARD)));
    let srv_copy = srv(copy_at);
    rig.write(2, &srv_copy);
    let slot2 = rig.slot(2, &srv_copy, ALIAS_COPY_CARD);
    rig.copy(2, 3);
    assert_eq!(rig.slot(3, &srv_copy, ALIAS_COPY_CARD), slot2, "CardAt::Copy in ALIAS_POOL takes fast copy path");
    rig.write(2, &View::Shader(0, None));
    assert_eq!(rig.all.buffer_copies_snapshot().refresh_ids, ids([copy_s.id()]));
    rig.write(3, &View::Shader(0, None));
    assert!(rig.all.buffer_copies_snapshot().refresh_ids.is_empty());

    // 3. Fast copy from CPU heap (>= sent) -> view heap (< sent) resolves UAV and clears on read-only Final.
    *rig.card.odd.lock().unwrap() = None;
    let cpu = cpu_memory(16);
    rig.all.cpu_heap_made(cpu, 16);
    write_at(&rig, cpu, &uav_alias);
    write_at(&rig, cpu + PLACE_BYTES, &srv(alias_at));
    assert_eq!(rig.all.buffers.tracked_places(), 0, "CPU heap writes must not pollute view heap");
    rig.all.copy(cpu, rig.handle(4));
    assert_eq!(rig.all.buffer_copies_snapshot().uav_ids, ids([alias_s.id()]), "fast copy from CPU heap must track UAV");
    rig.all.copy(cpu + PLACE_BYTES, rig.handle(4));
    assert!(rig.all.buffer_copies_snapshot().uav_ids.is_empty(), "fast copy of read-only Final from CPU heap clears target");
    rig.all.cpu_heap_ended(cpu, 16);

    // 4. Slow copy (put_behind, may_go == true) propagates CardAt::Copy SRV.
    *rig.card.odd.lock().unwrap() = Some((slow_at, CardAt::Copy(COPY_CARD + (2 << 20))));
    rig.write(5, &srv(slow_at));
    rig.copy(5, 6);
    rig.write(5, &View::Shader(0, None));
    assert_eq!(rig.all.buffer_copies_snapshot().refresh_ids, ids([slow_s.id()]));
    rig.write(6, &View::Shader(0, None));

    // 5. Copying Image (link_copy), Null, Empty, Freed/Held, and Ended view over a tracked target clears it.
    *rig.card.odd.lock().unwrap() = None;
    let freed_at = ALIAS_BASE + (8 << 20);
    let freed_s = fixed_range(0x4b21, freed_at);
    rig.write(10, &texture());
    rig.write(11, &View::Shader(0, None));
    for src in [10, 11, 13] {
        rig.write(14, &uav_alias);
        assert_eq!(rig.all.buffer_copies_snapshot().uav_ids, ids([alias_s.id()]));
        rig.copy(src, 14);
        assert!(rig.all.buffer_copies_snapshot().uav_ids.is_empty(), "copy from place {src} must clear target");
    }
    rig.write(12, &uav(freed_at));
    rig.free(12);
    rig.write(14, &uav_alias);
    assert_eq!(rig.all.buffer_copies_snapshot().uav_ids, ids([freed_s.id(), alias_s.id()]));
    rig.copy(12, 14);
    assert_eq!(rig.all.buffer_copies_snapshot().uav_ids, ids([freed_s.id()]), "copy from freed place must clear target while keeping freed source");
    rig.give_back(12);
    assert!(rig.all.buffer_copies_snapshot().uav_ids.is_empty());

    // Ended view copied via raw record copy -> copy re-resolve hits view_behind == None (on_copy_ended).
    let res = crate::resource::test_buffer_at(alias_at + 0x100, 256) as usize;
    crate::shadow::unregister(res, alias_at + 0x100);
    let ended = View::Unordered(res, 0, Some([39, 1, 0, 0, 16, 0, 0, 0, 1, 0]));
    rig.write(15, &ended);
    store_view(rig.handle(16), rig.words(15));
    crate::descriptor::forget(res);
    rig.write(17, &uav_alias);
    rig.write(15, &View::Shader(0, None));
    assert_eq!(rig.all.buffer_copies_snapshot().uav_ids, ids([alias_s.id()]));
    rig.copy(16, 17);
    assert!(rig.all.buffer_copies_snapshot().uav_ids.is_empty(), "ended-view copy must clear target");

    rig.all.buffers.assert_consistent();
    rig.all_given_back();
    assert_eq!(rig.all.buffers.tracked_places(), 0);
    assert!(crate::fixed::release(alias_at));
    assert!(crate::fixed::release(freed_at));
}

#[test]
fn freed_keeps_copy_until_given_back_and_survives_reuse_and_keep_for_picks() {
    let rig = Rig::new();
    let copy_at = WIN_BASE + 3 * WIN;
    let final_a = ALIAS_BASE + (3 << 20);
    let final_b = ALIAS_BASE + (4 << 20);

    let copy_s = crate::shadow::loose_window_for_test(copy_at, WIN);
    let fixed_a = fixed_range(0x4b30, final_a);
    let fixed_b = fixed_range(0x4b31, final_b);

    *rig.card.odd.lock().unwrap() = Some((copy_at, CardAt::Copy(COPY_CARD + (3 << 20))));
    rig.write(0, &srv(copy_at));
    *rig.card.odd.lock().unwrap() = None;
    rig.write(1, &uav(final_a));

    // Freed (including double-free) must keep copies while held for in-flight lists.
    rig.free(0);
    rig.free(0);
    rig.free(1);
    rig.submit();
    rig.submit();
    assert_eq!(rig.all.buffer_copies_snapshot().refresh_ids, ids([copy_s.id()]));
    assert_eq!(rig.all.buffer_copies_snapshot().uav_ids, ids([fixed_a.id()]));

    // given_back on a held freed place clears it.
    rig.give_back(0);
    assert!(rig.all.buffer_copies_snapshot().refresh_ids.is_empty());
    assert_eq!(rig.all.buffer_copies_snapshot().uav_ids, ids([fixed_a.id()]));

    // Reusing a freed place before given_back replaces the copy; late given_back must not clear the new copy.
    rig.write(1, &uav(final_b));
    assert_eq!(rig.all.buffer_copies_snapshot().uav_ids, ids([fixed_b.id()]));
    rig.give_back(1);
    assert_eq!(rig.all.buffer_copies_snapshot().uav_ids, ids([fixed_b.id()]), "late given_back must not drop reused place");

    // Reused place held by keep_for_picks: stale given_back must keep copy, then picks_over clears it.
    *rig.card.odd.lock().unwrap() = Some((copy_at, CardAt::Copy(COPY_CARD + (3 << 20))));
    rig.write(2, &srv(copy_at));
    rig.free(2);
    rig.write(2, &srv(copy_at));
    let list = rig.lists.begin();
    *rig.card.odd.lock().unwrap() = Some((copy_at, CardAt::NotMoved(HeapName::Coherent)));
    rig.all.unmoved.tell(copy_at, copy_at + 0x1000);
    rig.submit();
    assert_eq!(rig.all.buffer_copies_snapshot().refresh_ids, ids([copy_s.id()]), "keep_for_picks holds copy");
    rig.give_back(2);
    assert_eq!(rig.all.buffer_copies_snapshot().refresh_ids, ids([copy_s.id()]), "stale given_back ignores key-bearing keep_for_picks place");
    let _ = rig.lists.end(list);
    rig.submit();
    rig.submit();
    assert!(rig.all.buffer_copies_snapshot().refresh_ids.is_empty(), "picks_over clears once lists finish");

    // keep_for_picks followed by freed: picks_over skips freed place, then given_back clears it.
    *rig.card.odd.lock().unwrap() = Some((copy_at, CardAt::Copy(COPY_CARD + (3 << 20))));
    rig.write(3, &srv(copy_at));
    let list = rig.lists.begin();
    *rig.card.odd.lock().unwrap() = Some((copy_at, CardAt::NotMoved(HeapName::Coherent)));
    rig.all.unmoved.tell(copy_at, copy_at + 0x1000);
    rig.submit();
    rig.free(3);
    let _ = rig.lists.end(list);
    rig.submit();
    rig.submit();
    assert_eq!(rig.all.buffer_copies_snapshot().refresh_ids, ids([copy_s.id()]), "freed during keep_for_picks waits for given_back");
    rig.give_back(3);
    assert!(rig.all.buffer_copies_snapshot().refresh_ids.is_empty());

    rig.all.buffers.assert_consistent();
    rig.all_given_back();
    assert!(crate::fixed::release(final_a));
    assert!(crate::fixed::release(final_b));
}

#[test]
fn overwrites_and_emptied_remove_tracked_copy() {
    let rig = Rig::new();
    let copy_at = WIN_BASE + 4 * WIN;
    let final_at = ALIAS_BASE + (5 << 20);
    let copy_s = crate::shadow::loose_window_for_test(copy_at, WIN);
    let _fixed_s = fixed_range(0x4b40, final_at);

    let arm = |rig: &Rig, place: u32| {
        *rig.card.odd.lock().unwrap() = Some((copy_at, CardAt::Copy(COPY_CARD + (4 << 20))));
        rig.write(place, &srv(copy_at));
        assert_eq!(rig.all.buffer_copies_snapshot().refresh_ids, ids([copy_s.id()]));
    };

    // Image overwrite.
    arm(&rig, 0);
    rig.write(0, &texture());
    assert!(rig.all.buffer_copies_snapshot().refresh_ids.is_empty());

    // Ray structure overwrite.
    arm(&rig, 0);
    rig.write(0, &structure_view(0x4000_0000));
    assert!(rig.all.buffer_copies_snapshot().refresh_ids.is_empty());

    // Null overwrite.
    arm(&rig, 0);
    rig.write(0, &View::Shader(0, None));
    assert!(rig.all.buffer_copies_snapshot().refresh_ids.is_empty());

    // CardAt::NotMoved overwrite.
    arm(&rig, 0);
    *rig.card.odd.lock().unwrap() = Some((copy_at, CardAt::NotMoved(HeapName::Coherent)));
    rig.write(0, &srv(copy_at));
    assert!(rig.all.buffer_copies_snapshot().refresh_ids.is_empty());

    // Read-only CardAt::Final overwrite.
    arm(&rig, 0);
    *rig.card.odd.lock().unwrap() = None;
    rig.write(0, &srv(final_at));
    assert!(rig.all.buffer_copies_snapshot().refresh_ids.is_empty());

    // emptied (console_record path).
    arm(&rig, 0);
    rig.all.emptied(0);
    assert!(rig.all.buffer_copies_snapshot().refresh_ids.is_empty());

    rig.all.buffers.assert_consistent();
    rig.all_given_back();
    assert!(crate::fixed::release(final_at));
}

#[test]
fn answer_moved_and_kept_fast_path_update_copies_and_handle_ended() {
    let rig = Rig::new();
    let copy_at = WIN_BASE + 5 * WIN;
    let pieces_at = PIECES_BASE;
    let kept_at = WIN_BASE + 6 * WIN;

    let copy_s = crate::shadow::loose_window_for_test(copy_at, WIN);
    let pieces_s = crate::shadow::loose_window_for_test(pieces_at, WIN);

    // 1. NotMoved -> Copy adds copy; Copy -> Final (read-only SRV) removes it.
    *rig.card.odd.lock().unwrap() = Some((copy_at, CardAt::NotMoved(HeapName::Coherent)));
    rig.write(0, &srv(copy_at));
    assert!(rig.all.buffer_copies_snapshot().refresh_ids.is_empty());
    *rig.card.odd.lock().unwrap() = Some((copy_at, CardAt::Copy(COPY_CARD + (5 << 20))));
    rig.all.unmoved.tell(copy_at, copy_at + 0x1000);
    rig.submit();
    assert_eq!(rig.all.buffer_copies_snapshot().refresh_ids, ids([copy_s.id()]));
    *rig.card.odd.lock().unwrap() = None;
    rig.all.unmoved.tell(copy_at, copy_at + 0x1000);
    rig.submit();
    assert!(rig.all.buffer_copies_snapshot().refresh_ids.is_empty());
    rig.write(0, &View::Shader(0, None));

    // 2. keep_for_picks when memory returns before picks_over restores tracking.
    *rig.card.odd.lock().unwrap() = Some((copy_at, CardAt::Copy(COPY_CARD + (5 << 20))));
    rig.write(1, &srv(copy_at));
    let list = rig.lists.begin();
    *rig.card.odd.lock().unwrap() = Some((copy_at, CardAt::NotMoved(HeapName::Coherent)));
    rig.all.unmoved.tell(copy_at, copy_at + 0x1000);
    rig.submit();
    assert_eq!(rig.all.buffer_copies_snapshot().refresh_ids, ids([copy_s.id()]));
    *rig.card.odd.lock().unwrap() = Some((copy_at, CardAt::Copy(COPY_CARD + (6 << 20))));
    let _ = rig.lists.end(list);
    rig.submit();
    rig.submit();
    assert_eq!(rig.all.buffer_copies_snapshot().refresh_ids, ids([copy_s.id()]), "picks_over restores copy when memory returns");
    rig.write(1, &View::Shader(0, None));

    // 3. ended with picked_later == true keeps copy until picks_over (on_picks_over_null).
    let res_norm = crate::resource::test_buffer_at(copy_at + 0x2000, 4096) as usize;
    crate::shadow::unregister(res_norm, copy_at + 0x2000);
    let view_norm = View::Unordered(res_norm, 0, Some([39, 1, 0, 0, 16, 0, 0, 0, 1, 0]));
    *rig.card.odd.lock().unwrap() = Some((copy_at, CardAt::Copy(COPY_CARD + (5 << 20))));
    rig.write(2, &view_norm);
    assert_eq!(rig.all.buffer_copies_snapshot().uav_ids, ids([copy_s.id()]));
    let list = rig.lists.begin();
    crate::descriptor::forget(res_norm);
    rig.all.unmoved.tell(copy_at, copy_at + 0x4000);
    rig.submit();
    assert_eq!(rig.all.buffer_copies_snapshot().uav_ids, ids([copy_s.id()]), "ended non-Pieces view stays held for picks");
    let _ = rig.lists.end(list);
    rig.submit();
    rig.submit();
    assert!(rig.all.buffer_copies_snapshot().uav_ids.is_empty(), "picks_over clears ended view");

    // 4. ended with picked_later == false (HeapName::Pieces) clears immediately (on_ended_null).
    let res_pieces = crate::resource::test_buffer_at(pieces_at + 0x2000, 4096) as usize;
    crate::shadow::unregister(res_pieces, pieces_at + 0x2000);
    let view_pieces = View::Unordered(res_pieces, 0, Some([39, 1, 0, 0, 16, 0, 0, 0, 1, 0]));
    *rig.card.odd.lock().unwrap() = None;
    rig.write(3, &view_pieces);
    assert_eq!(rig.all.buffer_copies_snapshot().uav_ids, ids([pieces_s.id()]));
    let list = rig.lists.begin();
    crate::descriptor::forget(res_pieces);
    rig.all.unmoved.tell(pieces_at, pieces_at + 0x4000);
    rig.submit();
    assert!(rig.all.buffer_copies_snapshot().uav_ids.is_empty(), "ended Pieces view clears immediately without keep_for_picks");
    let _ = rig.lists.end(list);

    // 5. put Kept early return updates shadow ID when fixed range is replaced at the same address.
    let s1 = fixed_range(0x4b50, kept_at);
    let uav_kept = uav(kept_at);
    rig.write(4, &uav_kept);
    let slot = rig.slot(4, &uav_kept, kept_at);
    assert_eq!(rig.all.buffer_copies_snapshot().uav_ids, ids([s1.id()]));
    assert!(crate::fixed::release(kept_at));
    let s2 = fixed_range(0x4b51, kept_at);
    assert_ne!(s1.id(), s2.id());
    rig.write(4, &uav_kept);
    assert_eq!(rig.slot(4, &uav_kept, kept_at), slot, "same record bytes take the Kept early return");
    assert_eq!(rig.all.buffer_copies_snapshot().uav_ids, ids([s2.id()]), "Kept path must refresh replaced shadow ID");
    rig.write(4, &View::Shader(0, None));
    assert!(crate::fixed::release(kept_at));

    // 6. put Kept early return clears when CardAt::Copy(X) transitions to CardAt::Final(X) at same card address.
    *rig.card.odd.lock().unwrap() = Some((copy_at, CardAt::Copy(copy_at)));
    rig.write(5, &srv(copy_at));
    let copy_slot = rig.slot(5, &srv(copy_at), copy_at);
    assert_eq!(rig.all.buffer_copies_snapshot().refresh_ids, ids([copy_s.id()]));
    *rig.card.odd.lock().unwrap() = None;
    rig.write(5, &srv(copy_at));
    assert_eq!(rig.slot(5, &srv(copy_at), copy_at), copy_slot, "same card address hits Kept path");
    assert!(rig.all.buffer_copies_snapshot().refresh_ids.is_empty(), "Kept path must clear Copy -> Final read-only");

    rig.all.buffers.assert_consistent();
    rig.all_given_back();
}

#[test]
fn starved_and_refused_places_stay_untracked_until_fed() {
    let rig = Rig::new();
    let copy_at = WIN_BASE + 7 * WIN;
    let final_at = ALIAS_BASE + (6 << 20);
    let copy_s = crate::shadow::loose_window_for_test(copy_at, WIN);
    let fixed_s = fixed_range(0x4b60, final_at);

    // Refused write clears previous copy and tracks nothing.
    rig.write(0, &uav(final_at));
    assert_eq!(rig.all.buffer_copies_snapshot().uav_ids, ids([fixed_s.id()]));
    rig.card.refuses.store(true, SeqCst);
    *rig.card.odd.lock().unwrap() = Some((copy_at, CardAt::Copy(COPY_CARD + (7 << 20))));
    rig.write(0, &srv(copy_at));
    assert!(rig.homeless(0));
    assert!(rig.all.buffer_copies_snapshot().uav_ids.is_empty());
    assert!(rig.all.buffer_copies_snapshot().refresh_ids.is_empty());
    rig.card.refuses.store(false, SeqCst);

    // Exhaust all single slots so place 1 starves; feeding after freeing a slot adds the copy.
    let mut hands = Hands::new(rig.all.slots);
    let taken: Vec<u32> = std::iter::from_fn(|| Some(hands.take(Class::Single)).filter(|&slot| slot != NULL_SLOT)).collect();
    assert!(!taken.is_empty());
    rig.write(1, &srv(copy_at));
    assert!(rig.homeless(1), "place 1 must be starved");
    assert!(rig.all.buffer_copies_snapshot().refresh_ids.is_empty(), "starved place has NULL_SLOT and must not be tracked");

    // Return slots to the pool and run submissions so feed_buffers writes place 1 via put_behind.
    taken.iter().for_each(|&slot| rig.all.slots.let_go(slot));
    drop(hands);
    rig.submit();
    rig.submit();
    rig.submit();
    assert!(!rig.homeless(1), "feed_buffers must assign a slot to place 1");
    assert_eq!(rig.all.buffer_copies_snapshot().refresh_ids, ids([copy_s.id()]), "fed place must enter refresh_ids");

    rig.all.buffers.assert_consistent();
    rig.all_given_back();
    assert!(crate::fixed::release(final_at));
}

#[test]
fn cpu_heap_and_unsent_places_never_pollute_view_heap_set() {
    // Build a CardRecords with sent = 16 < count = 32 to test the unsent mapped range too.
    let memory: &'static mut [[u128; 2]] = Box::leak(vec![[0; 2]; PLACES as usize + 1].into_boxed_slice());
    let start = (memory.as_ptr() as u64).next_multiple_of(32);
    let rig = Rig::new();
    let card = rig.card;
    let numbers = Numbers::over(Vec::leak((0..1 << 10).map(|_| std::sync::atomic::AtomicU32::new(0)).collect()));
    // SAFETY: leaked backing memory lives for the whole test process.
    let places = unsafe { Places::new(start, PLACES, 16) };
    let all = CardRecords::new(places, rig.all.slots, numbers, card);

    let alias_at = ALIAS_BASE + (7 << 20);
    let copy_at = WIN_BASE + 8 * WIN;
    let alias_s = fixed_range(0x4b70, alias_at);
    let _copy_s = crate::shadow::loose_window_for_test(copy_at, WIN);

    let handle = |p: u32| start + PLACE_BYTES * u64::from(p);
    let write = |h: u64, view: &View| all.view(h, view, shows(view), key_for(view), |store| store());

    // Unsent mapped places (16..32) and CPU heap places (>= 32) never enter buffers.
    let cpu = cpu_memory(8);
    all.cpu_heap_made(cpu, 8);
    *card.odd.lock().unwrap() = Some((copy_at, CardAt::Copy(COPY_CARD + (8 << 20))));
    write(handle(16), &srv(copy_at));
    write(handle(31), &uav(copy_at));
    write(cpu, &uav(copy_at));
    *card.odd.lock().unwrap() = None;
    write(handle(17), &uav(alias_at));
    write(cpu + PLACE_BYTES, &uav(alias_at));
    assert_eq!(all.buffer_copies_snapshot(), BufferCopySets::default());
    assert_eq!(all.buffers.tracked_places(), 0);

    // Boundary place 15 (sent - 1) IS tracked; fast copy from unsent place 17 -> sent place 14 tracks UAV.
    write(handle(15), &uav(alias_at));
    assert_eq!(all.buffer_copies_snapshot().uav_ids, ids([alias_s.id()]));
    all.copy(handle(17), handle(14));
    assert_eq!(all.buffers.tracked_places(), 2);
    write(handle(15), &View::Shader(0, None));
    assert_eq!(all.buffer_copies_snapshot().uav_ids, ids([alias_s.id()]));
    assert_eq!(all.buffers.tracked_places(), 1);
    all.buffers.assert_consistent();

    for p in [14, 15, 16, 17, 31] {
        all.emptied(p);
    }
    all.cpu_heap_ended(cpu, 8);
    assert_eq!(all.buffers.tracked_places(), 0);
    all.buffers.assert_consistent();
    assert!(crate::fixed::release(alias_at));
    rig.all_given_back();
}

#[test]
fn multi_place_refcounts_and_uav_upgrade_downgrade() {
    let rig = Rig::new();
    let copy_at = WIN_BASE + 9 * WIN;
    let copy_s = crate::shadow::loose_window_for_test(copy_at, WIN);
    *rig.card.odd.lock().unwrap() = Some((copy_at, CardAt::Copy(COPY_CARD + (9 << 20))));

    // Two places name the same !only_held shadow: place 0 as SRV, place 1 as UAV.
    rig.write(0, &srv(copy_at));
    rig.write(1, &uav(copy_at));
    let snap = rig.all.buffer_copies_snapshot();
    assert_eq!((snap.refresh_ids, snap.uav_ids), (ids([copy_s.id()]), ids([copy_s.id()])));
    assert_eq!(rig.all.buffers.tracked_places(), 2);

    // Clearing the UAV drops uav_ids while place 0 keeps refresh_ids.
    rig.write(1, &View::Shader(0, None));
    let snap = rig.all.buffer_copies_snapshot();
    assert_eq!((snap.refresh_ids, snap.uav_ids), (ids([copy_s.id()]), ids([])));

    // Upgrading place 0 in-place (SRV -> UAV on same shadow) adds uav_ids; downgrading removes it.
    rig.write(0, &uav(copy_at));
    let snap = rig.all.buffer_copies_snapshot();
    assert_eq!((snap.refresh_ids, snap.uav_ids), (ids([copy_s.id()]), ids([copy_s.id()])));
    rig.write(0, &srv(copy_at));
    let snap = rig.all.buffer_copies_snapshot();
    assert_eq!((snap.refresh_ids, snap.uav_ids), (ids([copy_s.id()]), ids([])));

    // Clearing last place empties both sets and tracked_places.
    rig.write(0, &View::Shader(0, None));
    assert_eq!(rig.all.buffer_copies_snapshot(), BufferCopySets::default());
    assert_eq!(rig.all.buffers.tracked_places(), 0);
    assert_eq!(key_in(&read_words(rig.handle(0))), Some(key_for(&View::Shader(0, None))));
    rig.all.buffers.assert_consistent();
    rig.all_given_back();
}
