//! T3: the slots a filled table names stay what they were at the title's bind, whatever the title writes and submits before a worker runs the list.
//!
//! A submission here is the two steps it takes on the records, by the host's own clock of live lists; nothing goes through a queue.

use vesuvite_gpu_abi::ImageId;
use vesuvite_gpu_abi::view_record::WORD_SLOT;

use super::super::late::Words;
use super::*;
use crate::descriptor::View;
use crate::descriptor::cardrec::now::ShownId;
use crate::texevents::TestRefill;

/// Places of the title's views, past those the bench hands out.
const SOURCES: [u32; 3] = [800, 801, 802];
const FRESH: u32 = 810;
const SUBMISSIONS: u32 = 4;

/// The slot that the record at `at` names.
fn slot_in(at: u64) -> u32 {
    // SAFETY: a record in the bench's mapping, which no other thread writes.
    unsafe { (at as *const Words).read()[WORD_SLOT] & SLOT_MASK }
}

#[test]
fn a_list_that_waits_through_submissions_binds_the_slots_of_its_tables_whose_places_show_other_views() {
    if !alone(module_path!(), "a_list_that_waits_through_submissions_binds_the_slots_of_its_tables_whose_places_show_other_views") {
        return;
    }
    let code = programs();
    let mut b = with_workers();
    let [compute, vertices, meshes] = pipes(&code);
    let image = |n: u32| {
        let (texture, view) = TestRefill::unsent(0x5_C200_0000 + (u64::from(n) << 20), 0x5_BFF0_0000, ImageId::from_parts(n, 1));
        texture.hosted().set_sent(1);
        (texture, view)
    };
    let images = [1, 2, 3].map(image);
    // In the title's graphics heap, all of which the card has at its own address: a record names a slot of its own.
    let buffers = [0x2200_0000, 0x2210_0000].map(|at| typed(at, 64));
    *b.rig.card.odd.lock().unwrap() = None;
    b.rig.write(SOURCES[0], &buffers[0]);
    b.rig.write(SOURCES[1], &images[0].1);
    b.rig.write(SOURCES[2], &images[2].1);

    // One before the three tables and one behind them, in the same page of the title's.
    let [source, picture, moving] = SOURCES.map(|place| b.rig.words(place));
    let [before, buffer, picture, moving, behind] = [memory(5), source, picture, moving, memory(6)].map(|record| b.table(&[record]));
    assert_eq!([buffer, picture, moving, behind].map(|at| at - before), [32, 64, 96, 128]);
    let names = layout(1, [&[0], &[], &[]]);
    let calls: Vec<Call> = [Call::work(&compute, buffer, Some(names)), Call::work(&vertices, picture, Some(names)), Call::work(&meshes, moving, Some(names))].into_iter().flatten().collect();
    let here = in_place(&mut b, &calls);

    let gates = all_workers_held();
    let list = TitleList::new(&b);
    list.calls(&calls);
    list.close();
    let slots = [buffer, picture, moving].map(slot_in);
    let shows_image = |n: u32| InSlot::Image(ShownId::Image(ImageId::from_parts(n, 1)));
    let shown = [InSlot::Typed(buffers[0].clone()), shows_image(1), shows_image(3)].map(Some);
    let shows = |b: &Bench| slots.map(|slot| b.rig.card.at(slot));
    assert_eq!(shows(&b), shown);

    // The title goes on: other views where two of the tables were filled from, another texture under the view of the third, other tables beside them, and submissions, in each of which it makes two more views.
    b.rig.write(SOURCES[0], &buffers[1]);
    b.rig.write(SOURCES[1], &images[1].1);
    images[2].0.placed_again(ImageId::from_parts(4, 1));
    [before, behind].into_iter().for_each(|at| rewrite(at, memory(9)));
    let mut handed_out = Vec::new();
    for n in 0..SUBMISSIONS {
        b.rig.settle_of_the_host();
        assert_eq!(shows(&b), shown, "submission {n}: the list is live, so nobody else gets its slots");
        let at = 0x2100_0000 + 0x1000 * u64::from(n);
        for (place, view) in [(FRESH + 2 * n, View::Constant(at, 256)), (FRESH + 2 * n + 1, typed(at, 64))] {
            b.rig.write(place, &view);
            handed_out.push(b.rig.words(place)[WORD_SLOT] & SLOT_MASK);
        }
    }
    // What the places the tables were filled from name by now.
    handed_out.extend(SOURCES.map(|place| b.rig.words(place)[WORD_SLOT] & SLOT_MASK));
    assert!(handed_out.iter().all(|slot| *slot != NULL_SLOT && !slots.contains(slot)), "{slots:?} went to another view: {handed_out:?}");
    assert!(b.backend.take_records_binds().is_empty());

    gates.iter().for_each(|gate| gate.open());
    let there = by_workers(&b, KINDS);
    assert!(there.iter().all(|bind| bind.cmd == list.cmd));
    assert_eq!([compute.slots(&there[0]), vertices.slots(&there[1]), meshes.slots(&there[2])], [vec![slots[0]], vec![slots[1]; 2], vec![slots[2]; 2]]);
    here.iter().zip(&there).for_each(|(here, there)| same_but(here, there, &[]));
    list.is_through(&b, KINDS);
    b.rig.settle_of_the_host();
    assert_eq!(shows(&b), shown, "it is not sent yet");
    // It was this list alone that kept them.
    list.release();
    b.rig.settle_of_the_host();
    let [now, before] = [shows(&b), shown];
    assert!(now.iter().zip(&before).all(|(now, before)| now != before), "{now:?}");
    ended(2 * KINDS, 0);
}
