//! The cases by name.

use super::*;
use crate::descriptor::cardrec::record::Shows;
use crate::descriptor::cardrec::test_rig::PLACES;
use crate::descriptor::key_for;

alone!(one_texture_two_handles_the_second_batch_dropped, |rig| {
    let (a, b) = (HANDLE | 0x0001_0000_0801, HANDLE | 0x0001_0000_0802);
    let (texture, at_a) = TestRefill::unsent(a, 0x5_BFF0_0000, id(1));
    let at_b = texture.also_at(b);
    rig.write(0, &at_a);
    rig.write(1, &at_b);
    assert_eq!((rig.seen(0), rig.seen(1)), (None, None));
    // The drain sends it for the first handle; the second one's own exchange never comes.
    texture.hosted().set_sent(1);
    agrees(rig, &[(0, shows(1)), (1, shows(1))], "both handles");
    rig.all_given_back();
});

alone!(keys_noted_and_worked_off_between_the_two_counts_are_not_negative, |rig| {
    rig.all.notes.note(Key::At(1));
    let gate = TestGate::new();
    let waiting = std::thread::scope(|scope| {
        let count = scope.spawn(|| {
            hold_at(Stop::BetweenCounts, None, &gate);
            rig.all.notes.waiting()
        });
        gate.wait_paused();
        rig.all.notes.note(Key::At(2));
        rig.all.work_off();
        gate.resume();
        count.join().unwrap()
    });
    assert_eq!((waiting, rig.all.notes.waiting()), (2, 0), "too many at most, which costs a fill one more look");
});

alone!(new_target_at_the_old_pointer_while_old_places_wait, |rig| {
    const AT: u64 = 0x5_B000_0000;
    let old = test_texture_at(AT, &flat(28, UNORDERED));
    test_show(old, image(1));
    let view = View::Unordered(old as usize, 0, None);
    rig.write(0, &view);
    test_release(old);
    let mut others = Vec::new();
    let new = loop {
        let object = test_texture_at(AT, &flat(28, UNORDERED));
        if object == old {
            break object;
        }
        others.push(object);
        assert!(others.len() < 4096, "no new object at the old pointer");
    };
    test_show(new, image(2));
    rig.write(1, &view);
    rig.all.work_off();
    assert_eq!((rig.seen(0), rig.seen(1)), (shows(1), shows(2)), "the title's frames for the old one begin");
    rig.settle();
    agrees(rig, &[(1, shows(2))], "the new target");
    assert_eq!((rig.filled(0), rig.recorded(0)), (NULL_SLOT, NULL_SLOT), "the old one is over");
    rig.all_given_back();
});

alone!(stencil_moves_between_the_link_and_the_fill, |rig| {
    let object = test_texture_at(0x5_B100_0000, &flat(45, DEPTH | UNORDERED));
    let cell = cell_of(object).map(|cell| cell.id());
    let twin = Twin::test_twin_of(cell, image(2).0, true, Some(image(3).0));
    test_show(object, (image(1).0, Some(Arc::clone(&twin))));
    rig.write(0, &View::Shader(object as usize, Some(srv(47))));
    rig.write(1, &View::Shader(object as usize, Some(srv(46))));
    assert_eq!((rig.seen(0), rig.seen(1)), (shows(1), shows(1)));
    twin.stencil.note_viewed();
    twin.stencil.note_shader_writes();
    twin.stencil.advance();
    assert_eq!(rig.seen(0), shows(2), "before shaders may write the twin only");
    agrees(rig, &[(0, shows(2)), (1, shows(1))], "the stencil moves, the depth plane stays");
    twin.stencil.note_drawn();
    twin.stencil.advance();
    agrees(rig, &[(0, shows(1))], "and back");
    rig.all_given_back();
});

alone!(memory_reused_before_leaving_ends, |rig| {
    const AT: u64 = 0x5_B200_0000;
    let (texture, view) = streamed(AT, 1);
    rig.write(0, &view);
    let list = rig.lists.begin();
    crate::texevents::unmapped(AT as usize, 1 << 16);
    rig.submit();
    assert_eq!(rig.seen(0), shows(1), "gone, and still in the picture of this frame");
    texture.placed_again(id(2));
    crate::frame::begin_for_test();
    crate::frame::begin_for_test();
    rig.submit();
    let _ = rig.lists.end(list);
    rig.settle();
    agrees(rig, &[(0, shows(2))], "the wait of the old texture is over");
    assert_eq!(rig.all.slots.fill().away, 1);

    crate::texevents::unmapped(AT as usize, 1 << 16);
    rig.settle();
    assert_eq!((rig.seen(0), rig.filled(0)), (None, NULL_SLOT), "and with nothing there it goes null");
    rig.all_given_back();
});

alone!(who_waits_for_an_image_being_made_holds_up_no_question, |rig| {
    const AT: u64 = 0x5_BF00_0000;
    let object = test_texture_at(AT, &flat(28, 0)) as usize;
    let gate = TestGate::new();
    std::thread::scope(|scope| {
        // Under the lock of the making, and about to note its end.
        scope.spawn(|| {
            hold_at(Stop::BeforeNote, Some(cell(object as This)), &gate);
            assert!(crate::resource::host_side(object as This).is_none(), "refused, with no backend");
        });
        gate.wait_paused();
        let (asked, is_asked) = mpsc::channel();
        let feed = scope.spawn(move || {
            asked.send(()).unwrap();
            crate::resource::textures_at(AT).len()
        });
        is_asked.recv().unwrap();
        for _ in 0..100 {
            std::thread::sleep(std::time::Duration::from_micros(200));
            rig.write(0, &placed_srv(AT));
        }
        assert!(!feed.is_finished(), "it does wait for the making");
        gate.resume();
        assert_eq!(feed.join().unwrap(), 1);
    });
    rig.settle();
    rig.all_given_back();
});

alone!(what_leaves_is_asked_again_when_its_wait_is_over, |rig| {
    const AT: u64 = 0x5_BB00_0000;
    let (texture, view) = streamed(AT, 1);
    rig.write(0, &view);
    crate::texevents::unmapped(AT as usize, 1 << 16);
    rig.submit();
    assert_eq!(rig.seen(0), shows(1));
    let gate = TestGate::new();
    std::thread::scope(|scope| {
        // The new texture is there, and its key is not noted yet.
        scope.spawn(|| {
            hold_at(Stop::BeforeNote, Some(Key::At(AT)), &gate);
            texture.placed_again(id(2));
        });
        gate.wait_paused();
        rig.settle();
        assert_eq!(rig.seen(0), shows(2), "never null in between");
        gate.resume();
    });
    agrees(rig, &[(0, shows(2))], "and with the note");
    rig.all_given_back();
});

alone!(number_reused_after_its_source_changed, |rig| {
    const AT: u64 = 0x5_B300_0000;
    let [first, second] = [0, 1].map(|n| test_texture_at(AT + (n << 20), &flat(28, UNORDERED)));
    test_show(first, image(1));
    test_show(second, image(2));
    rig.write(0, &writes(AT, flat(28, UNORDERED)));
    let number = rig.number(0);
    let list = rig.lists.begin();
    rig.write(0, &View::Shader(0, None));
    rig.submit();
    rig.write(1, &writes(AT + (1 << 20), flat(28, UNORDERED)));
    assert_ne!(rig.number(1), number, "a list may still fill a table from it");
    let _ = rig.lists.end(list);
    rig.submit();
    rig.write(1, &writes(AT + (1 << 20), flat(28, UNORDERED)));
    assert_eq!(rig.number(1), number, "given out again");
    test_release(first);
    agrees(rig, &[(1, shows(2))], "its old object's change is none of its own");
    rig.settle();
    assert_eq!((rig.seen(1), rig.filled(1)), (shows(2), rig.recorded(1)), "nor is that object's end");
    rig.all_given_back();
});

alone!(freed_place_keeps_its_picture_while_its_texture_moves, |rig| {
    let handle = HANDLE | 0x0001_0000_0803;
    let (texture, view) = TestRefill::unsent(handle, 0x5_BFF0_0000, id(1));
    texture.hosted().set_sent(1);
    let next = texture.next(id(2));
    rig.write(0, &view);
    rig.write(1, &view);
    let slot = rig.recorded(0);
    collected(rig);
    rig.free(0);
    next();
    rig.settle();
    assert_eq!(collected(rig).iter().map(|(place, _)| *place).collect::<Vec<_>>(), [1], "the card keeps what the freed place showed");
    assert_eq!((rig.card.at(slot), rig.seen(1)), (shows(1), shows(2)));
    rig.give_back(0);
    assert_eq!(collected(rig), [(0, NULL_SLOT)]);
    rig.settle();
    assert_eq!(rig.card.at(slot), None);
    // An unsent write goes up from the copy kept at the free.
    rig.write(2, &view);
    let slot = rig.recorded(2);
    rig.free(2);
    assert_eq!(collected(rig), [(2, slot)]);
    rig.all_given_back();
});

alone!(a_view_written_into_a_place_being_freed_is_not_wiped_by_the_free, |rig| {
    let (_texture, view) = streamed(0x5_BC00_0000, 1);
    rig.write(0, &view);
    let gate = TestGate::new();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let _gates = crate::descriptor::test_gate::install_record_gates(Some(gate.clone()), None);
            rig.free(0);
        });
        gate.wait_paused();
        assert!(rig.all.places.try_take(0).is_none(), "nobody has the place before its old record is cleared");
        let writer = scope.spawn(|| rig.write(0, &view));
        gate.resume();
        writer.join().unwrap();
    });
    agrees(rig, &[(0, shows(1))], "written after the free");
    rig.all_given_back();
});

// The number is dropped, a submission gives it its ticket, a list begins and finds it in the old record all the same, and then it is another view's: so the old record goes in the hold that drops the number.
alone!(a_number_is_dropped_in_the_hold_that_ends_its_record, |rig| {
    let (_texture, view) = streamed(0x5_BD00_0000, 1);
    rig.write(9, &View::Constant(0x2100_0000, 256));
    type End<'a> = (&'a str, &'a (dyn Fn() + Sync));
    let ends: [End; 5] = [
        ("a buffer view", &|| rig.write(0, &View::Constant(0x2100_0000, 256))),
        ("a null view", &|| rig.write(0, &View::Shader(0, None))),
        ("a copy of a buffer view", &|| rig.copy(9, 0)),
        ("a copy of an empty place", &|| rig.copy(8, 0)),
        ("the title's free", &|| rig.free(0)),
    ];
    for (what, end) in ends {
        rig.write(0, &view);
        let number = rig.number(0);
        let gate = TestGate::new();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let _gates = crate::descriptor::test_gate::install_record_gates(Some(gate.clone()), None);
                end();
            });
            gate.wait_paused();
            let (there, held) = (rig.number(0) == number, rig.all.test_held());
            gate.resume();
            assert!(there && held, "{what}: the old record is there, and nothing can stamp or free its number");
        });
        rig.settle();
    }
    rig.all_given_back();
});

// A context of the title's: its places are linked as any other, and the card never gets them.
alone!(an_image_view_in_a_heap_no_shader_sees_moves_with_its_image_and_ends_with_the_heap, |rig| {
    const VIEWS: u32 = 3128;
    let memory = Box::leak(vec![[0u128; 2]; VIEWS as usize + 1].into_boxed_slice());
    let context = (memory.as_ptr() as u64).next_multiple_of(32);
    let (texture, view) = TestRefill::unsent(0x5_BE00_0000, 0x5_BFF0_0000, id(1));
    rig.all.cpu_heap_made(context, VIEWS);
    let at = context + 32 * 700;
    rig.all.view(at, &view, Shows::Image, key_for(&view), |store| store());
    rig.all.copy(at, rig.handle(0));
    collected(rig);
    texture.hosted().set_sent(1);
    agrees(rig, &[(0, shows(1))], "the copy in the view heap");
    let record: [u32; 8] = read_words(at);
    assert_eq!((Number(record[WORD_SIZE]), record[4]), (rig.number(0), rig.recorded(0)), "one number, moved at both places");
    assert_eq!(collected(rig), [], "only the view heap's place was the card's");

    rig.all.cpu_heap_ended(context, VIEWS);
    memory.fill([u128::MAX; 2]);
    crate::texevents::unmapped(0x5_BE00_0000, 1 << 16);
    rig.settle();
    assert!(memory.iter().all(|record| *record == [u128::MAX; 2]), "nothing of ours goes into the memory of a heap that ended");
    assert_eq!(rig.recorded(0), NULL_SLOT);
    rig.all_given_back();
});

alone!(a_given_up_texture_gives_way_to_the_one_that_waits_behind_it, |rig| {
    let handle = HANDLE | 0x0001_0000_0804;
    let (texture, view) = TestRefill::unsent(handle, 0x5_BFF0_0000, id(1));
    let next = texture.next(id(2));
    rig.write(0, &view);
    assert_eq!(rig.recorded(0), NULL_SLOT);
    texture.given_up();
    rig.all.work_off();
    assert_eq!(rig.recorded(0), NULL_SLOT, "the next one is not sent yet");
    next();
    agrees(rig, &[(0, shows(2))], "the record was told that the next one is the handle's");
    // One that was sent stays, whoever gives it up.
    let (sent, view) = streamed(0x5_B500_0000, 3);
    rig.write(1, &view);
    sent.given_up();
    agrees(rig, &[(1, shows(3))], "it is on the card");
    rig.settle();
    rig.all_given_back();
});

alone!(a_texture_at_another_residency_stays_until_the_next_one_is_sent, |rig| {
    const AT: u64 = 0x5_B400_0000;
    let (_old, view) = streamed(AT, 1);
    let (new, moved) = TestRefill::unsent(AT + (1 << 20), 0x5_BFF0_0020, id(2));
    rig.write(0, &view);
    let slot = rig.recorded(0);
    for _ in 0..2 {
        rig.write(0, &moved);
        assert_eq!(rig.recorded(0), slot, "the fresh range's copy is not queued yet");
    }
    let other = placed_srv(AT + (2 << 20));
    let mut unlike = other.clone();
    if let View::Placed(_, resource, _) = &mut unlike {
        resource[4] = 128;
    }
    rig.write(1, &view);
    rig.write(1, &unlike);
    assert_eq!(rig.recorded(1), NULL_SLOT, "another texture: nothing of the old one");
    new.hosted().set_sent(1);
    agrees(rig, &[(0, shows(2))], "sent");
    rig.settle();
    assert_eq!(rig.card.at(slot), None, "and the old one ends");
    rig.all_given_back();
});

// The title gives the old range up while the place shows it still. Its image is held by the slot alone then: until the next one's copy is queued, and from there until every list is through that could read it.
alone!(the_picture_before_is_held_until_the_next_one_is_sent_and_every_list_is_through, |rig| {
    const AT: u64 = 0x5_B400_0000;
    let (old, view) = streamed(AT, 1);
    let (new, moved) = TestRefill::unsent(AT + (1 << 20), 0x5_BFF0_0020, id(2));
    let lives = old.lives();
    rig.write(0, &view);
    let slot = rig.recorded(0);
    rig.write(0, &moved);
    drop(old);
    rig.settle();
    rig.settle();
    assert_eq!((rig.recorded(0), rig.card.at(slot), lives()), (slot, shows(1), true), "however long the next one takes");

    // A list fills its table while the picture before is shown.
    let list = rig.lists.begin();
    assert_eq!(rig.filled(0), slot);
    new.hosted().set_sent(1);
    agrees(rig, &[(0, shows(2))], "the next one is sent");
    rig.settle();
    rig.settle();
    assert_eq!((rig.card.at(slot), lives()), (shows(1), true), "the list may read it still");
    let _ = rig.lists.end(list);
    rig.settle();
    assert_eq!((rig.card.at(slot), lives()), (None, false), "and nobody any more");
    rig.all_given_back();
});

// Counted in every build: from the title's write of the next range's view to the submission that has its copy, and the tables filled meanwhile.
alone!(the_picture_before_is_counted_for_as_long_as_it_is_shown, |rig| {
    use super::super::kept::{line, seen};
    use super::tables::memory;
    use crate::tablefill::test_tables::layout;
    const AT: u64 = 0x5_B400_0000;
    let (_old, view) = streamed(AT, 1);
    let next = |n: u64| TestRefill::unsent(AT + (n << 20), 0x5_BFF0_0020, id(1 + n as u32));
    let ((_skipped, skipped), (new, moved), (_never, never)) = (next(1), next(2), next(3));
    rig.write(0, &view);
    rig.write(1, &view);
    let (table, runs) = (memory(2), layout(2, [&[0, 1], &[], &[]]));
    let fill = |places: [u32; 2]| {
        places.into_iter().enumerate().for_each(|(n, place)| store_view(table + 32 * n as u64, rig.words(place)));
        crate::tablefill::filled(table, runs);
    };
    fill([0, 1]);
    assert_eq!(seen(), [0; 6], "its own picture");
    rig.write(0, &skipped);
    crate::frame::begin_for_test();
    // The range after that is there before that one's copy went: it is the first picture still.
    rig.write(0, &moved);
    crate::frame::begin_for_test();
    fill([1, 1]);
    fill([0, 1]);
    fill([0, 0]);
    assert_eq!(seen(), [2, 0, 1, 0, 2, 3]);
    new.hosted().set_sent(1);
    fill([0, 1]);
    assert_eq!(seen(), [2, 1, 1, 2, 2, 3], "two frames, and the fill behind its copy names its own");
    rig.write(0, &never);
    rig.free(0);
    rig.give_back(0);
    assert_eq!(seen(), [3, 1, 2, 2, 2, 3], "one went with its place");
    assert!(line().starts_with("picture_before[views=3 got_own=1 went=2 now=0; until_own: longest_frames=2 longest_ms="), "{}", line());
    assert!(line().contains(" mean_frames=2.00 ") && line().ends_with("; table_fills=2 entries=3]"), "{}", line());
    rig.settle();
});

/// The check of named slots (`VSV_RECORD_CHECK`) takes the picture before for what it is, and another texture's still for a fault.
#[test]
fn the_check_knows_the_picture_before_from_another_textures() {
    use crate::descriptor::cardrec::named::{OfList, faults, shown_before};
    let test = "descriptor::cardrec::record::links::links_tests::named::the_check_knows_the_picture_before_from_another_textures";
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_CARDREC_LINKS", test, |command| {
        command.env("VSV_RECORD_CHECK", "1");
    }) {
        return;
    }
    let rig = &Rig::new().installed();
    const AT: u64 = 0x5_B400_0000;
    let (_old, view) = streamed(AT, 1);
    let (new, moved) = TestRefill::unsent(AT + (1 << 20), 0x5_BFF0_0020, id(2));
    let (_other, stranger) = streamed(AT + (2 << 20), 3);
    rig.write(0, &view);
    let slot = rig.recorded(0);
    rig.write(0, &moved);
    rig.write(1, &stranger);
    let list = OfList::default();
    let bind = |record| list.note(|| 5, "vs + ps", [(1, 5, record, 0)].into_iter());
    let told = || (faults().map(|fault| fault.get()), shown_before());
    bind(rig.words(0));
    assert_eq!((rig.recorded(0), told()), (slot, ([0; 5], 1)));
    // The slot of the picture before under the view of a third texture.
    let mut wrong = rig.words(1);
    wrong[4] = slot;
    bind(wrong);
    assert_eq!(told(), ([0, 0, 1, 0, 0], 1));
    // Once the next one is sent the place shows it, and a table filled before that reads the one before rightly.
    let before = rig.words(0);
    new.hosted().set_sent(1);
    rig.all.work_off();
    assert_ne!(rig.recorded(0), slot);
    bind(rig.words(0));
    assert_eq!(told(), ([0, 0, 1, 0, 0], 1));
    bind(before);
    assert_eq!(told(), ([0, 0, 1, 0, 0], 2));
}

alone!(copies_share_the_number_and_an_equal_view_keeps_the_slot, |rig| {
    let object = test_texture_at(0x5_B500_0000, &flat(28, UNORDERED));
    let (view, other) = (View::Unordered(object as usize, 0, None), writes(0x5_B500_0000, flat(28, UNORDERED)));
    rig.write(0, &view);
    rig.copy(0, 1);
    rig.copy(1, 2);
    rig.copy(2, 1);
    rig.write(3, &other);
    rig.copy(0, 3);
    rig.copy(3, 3);
    assert!([1, 2, 3].iter().all(|&place| rig.number(place) == rig.number(0)));
    test_show(object, image(1));
    agrees(rig, &[0, 1, 2, 3].map(|place| (place, shows(1))), "all move at once");
    let slot = rig.recorded(0);
    rig.write(0, &view);
    assert!(rig.recorded(0) == slot && rig.number(0) != rig.number(1), "a number of its own, the same view of the same image");
    rig.write(1, &View::Shader(0, None));
    rig.free(2);
    rig.give_back(2);
    rig.settle();
    assert_eq!(rig.seen(3), shows(1), "until the last place is gone");
    // The title's own copy over a numbered place, past every device call, is no copy of that number.
    rig.write(4, &other);
    crate::descriptor::stripes::store_view(rig.handle(5), rig.words(4));
    rig.copy(5, 6);
    assert_ne!(rig.number(6), rig.number(4));
    agrees(rig, &[(6, shows(1))], "written anew");
    // To a place nobody maps and back: no number out there, and one of its own here.
    let outside = Box::leak(Box::new([[0u128; 2]; 2]));
    let outside = (outside.as_ptr() as u64).next_multiple_of(32);
    rig.all.copy(rig.handle(6), outside);
    let words: [u32; 8] = read_words(outside);
    assert_eq!((words[WORD_SIZE], words[4]), (0, NULL_SLOT));
    rig.all.copy(outside, rig.handle(7));
    agrees(rig, &[(7, shows(1))], "back from there");
    rig.all_given_back();
});

alone!(a_refused_image_is_asked_for_once_and_an_ended_object_gives_null, |rig| {
    let object = test_texture_at(0x5_B600_0000, &flat(28, UNORDERED));
    rig.write(0, &View::Unordered(object as usize, 0, None));
    let number = rig.number(0);
    assert_eq!(rig.all.test_word(number), NOT_MADE);
    assert_eq!(rig.filled(0), NULL_SLOT);
    assert!(test_tried(object), "the fill had it made, and there is no backend");
    assert_eq!(rig.all.test_word(number), NULL_SLOT, "no fill asks again");
    let ended = test_texture_at(0x5_B700_0000, &flat(28, UNORDERED));
    rig.write(1, &View::Unordered(ended as usize, 0, None));
    test_release(ended);
    assert_eq!(rig.all.ask(rig.number(1)), NULL_SLOT, "the pointer is not followed");
    agrees(rig, &[(1, None)], "ended");
    rig.all_given_back();
});

// 32 places of one address, a number each, and another key behind it.
alone!(a_hold_ends_after_64_places_and_a_key_is_done_with_its_last_number, |rig| {
    const AT: u64 = 0x5_B800_0000;
    let object = test_texture_at(AT, &flat(28, UNORDERED));
    let view = writes(AT, flat(28, UNORDERED));
    (0..PLACES).for_each(|place| rig.write(place, &view));
    rig.all.work_off();
    test_show(object, image(1));
    for _ in 0..5 {
        rig.all.notes.note(Key::At(AT));
    }
    let (noted, mut holds) = (rig.all.notes.noted(), 0);
    let mut done = vec![rig.all.notes.done()];
    while rig.all.notes.waiting() != 0 {
        rig.all.hold().work(rig.all);
        done.push(rig.all.notes.done());
        holds += 1;
    }
    assert_eq!((holds, *done.last().unwrap()), (3, noted), "6 keys of 32 numbers, 64 a hold");
    assert_eq!(rig.seen(PLACES - 1), shows(1));
    rig.all.hold().work(rig.all);
    assert_eq!(rig.all.notes.done(), noted, "nothing left");
    rig.all_given_back();
});

// Wrong states made by hand, and a wait that does not end.
alone!(the_round_finds_what_is_lost_and_what_waits, |rig| {
    let lost = || report::LOST.get();
    let rounds = |n: usize| (0..n).for_each(|_| rig.all.point_2());
    let object = test_texture_at(0x5_B900_0000, &flat(28, UNORDERED));
    test_show(object, image(1));
    let (upload, waits) = TestRefill::unsent(0x5_BA00_0000, 0x5_BFF0_0000, id(2));
    rig.write(0, &View::Unordered(object as usize, 0, None));
    rig.write(1, &waits);
    rig.copy(0, 2);
    rig.write(3, &View::Constant(0x2100_0000, 256));
    rounds(3);
    let [numbers, places] = [&report::NUMBERS_CHECKED, &report::PLACES_CHECKED].map(report::Checked::seen);
    assert!(numbers[0] >= 6 && numbers[1] >= 2 && places[0] >= 8 && places[1] >= 2, "{numbers:?} {places:?}");
    assert_eq!((lost(), report::WAITING_UNSENT.get()), (0, 0));
    (0..=LONG_WAIT).for_each(|_| crate::frame::begin_for_test());
    rounds(3);
    assert_eq!((lost(), report::WAITING_UNSENT.get()), (0, 1), "said once a wait");
    upload.hosted().set_sent(1);
    rounds(3);
    assert_eq!(lost(), 0);

    rig.all.links.lock().unwrap().planted = true;
    store_slot(rig.handle(2), 7);
    rounds(1);
    let word = lost();
    assert!(word >= 1, "word 4 of a place");
    store_slot(rig.handle(2), rig.recorded(0));
    rounds(1);
    assert_eq!(lost(), word);
    store_slot(rig.handle(3), 9);
    rounds(1);
    assert!(lost() > word, "a buffer's");
    rig.write(3, &View::Shader(0, None));

    // A state that changed with no note: a suspect first, lost if it stays.
    let before = lost();
    rig.all.test_silently(|| test_show(object, image(3)));
    rounds(3);
    assert_eq!(lost(), before, "its note may still be on the way");
    (0..9).for_each(|_| crate::frame::begin_for_test());
    rounds(1);
    assert!(lost() > before);
    rig.all.notes.note(cell(object));
    let before = lost();
    (0..9).for_each(|_| crate::frame::begin_for_test());
    rounds(3);
    assert_eq!(lost(), before, "asked again, it is right");
});

const LONG_WAIT: u32 = 120;

// In memory of the title's own: it may give that away as soon as its release returned, while the heap itself ends behind the lists.
#[test]
fn a_released_heaps_memory_is_left_alone_though_lists_hold_packets() {
    use crate::descriptor::{HEAP_IIDS, create_heap, create_placed_uav, release};
    if !alone(module_path!(), "a_released_heaps_memory_is_left_alone_though_lists_hold_packets") {
        return;
    }
    const AT: u64 = 0x5_BA00_0000;
    let rig = Rig::with(1 << 14).installed();
    let object = test_texture_at(AT, &flat(28, UNORDERED));
    test_show(object, image(1));
    let memory: &'static mut [[u128; 2]] = Box::leak(vec![[0; 2]; 9].into_boxed_slice());
    let start = (memory.as_ptr() as u64).next_multiple_of(32);
    let desc = [0, 8, 0, 1, start as u32, (start >> 32) as u32, 8 * 32, 0u32];
    let mut heap = std::ptr::null();
    assert_eq!(create_heap(std::ptr::null(), desc.as_ptr().cast(), &HEAP_IIDS[0], &mut heap), 0);
    let View::Placed(_, resource, view) = writes(AT, flat(28, UNORDERED)) else { unreachable!() };
    create_placed_uav(std::ptr::null(), &resource, &view, start + 32 * 3);
    rig.all.work_off();
    assert_eq!(rig.all.places.cpu_heaps(), (1, 1));

    let list = std::thread::spawn(crate::test_child::WaitingList::new).join().unwrap();
    assert_eq!(release(heap), 0);
    assert!(list.waits() && crate::list::releases::waits_at(start), "the heap stands behind the list");
    memory.fill([u128::MAX; 2]);
    let untouched = |memory: &[[u128; 2]]| memory.iter().all(|record| *record == [u128::MAX; 2]);
    test_show(object, image(2));
    rig.all.work_off();
    assert!(untouched(memory), "the new slot goes to no place of the heap");
    assert_eq!(rig.all.places.cpu_heaps(), (0, 0));
    list.sent();
    assert!(!crate::list::releases::waits_at(start) && untouched(memory), "nor does the heap's end clear one");
    rig.settle();
    rig.all_given_back();
}

// A context writes the textures of its draws over one another; by description this one could be the last one at another residency.
alone!(an_unsent_texture_shows_no_other_draws_picture_in_a_contexts_heap, |rig| {
    const AT: u64 = 0x5_A900_0000;
    let (_last, view) = streamed(AT, 1);
    let (next, unsent) = TestRefill::unsent(AT + (1 << 20), 0x5_BFF0_0020, id(2));
    assert!(crate::texevents::one_texture(&view, &unsent));
    let memory: &'static [[u128; 2]] = Box::leak(vec![[0; 2]; 9].into_boxed_slice());
    let start = (memory.as_ptr() as u64).next_multiple_of(32);
    rig.all.cpu_heap_made(start, 8);
    let write = |n: u64, view: &View| rig.all.view(start + 32 * n, view, Shows::Image, key_for(view), |store| store());
    let slot = |n: u64| read_words::<8>(start + 32 * n)[4] & SLOT_MASK;
    write(3, &view);
    assert_eq!(rig.card.at(slot(3)), shows(1));
    write(3, &unsent);
    assert_eq!(slot(3), NULL_SLOT);
    rig.all.copy(start + 32 * 3, rig.handle(0));
    assert_eq!(rig.recorded(0), NULL_SLOT, "nor in a table filled from it");
    next.hosted().set_sent(1);
    rig.all.work_off();
    assert_eq!(rig.card.at(slot(3)), shows(2), "its own once that is sent");
    agrees(rig, &[(0, shows(2))], "in the table too");
    rig.all.cpu_heap_ended(start, 8);
    rig.all_given_back();
});
