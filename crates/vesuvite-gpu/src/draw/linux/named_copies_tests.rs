//! `crate::fixed::card_of` for the copies of the title's buffer objects, through the table of title buffers.

use super::tests::MockDrawBackend;
use crate::bufobj::{Heap, Leave, Object};
use crate::fixed::{CardAt, HeapName, card_of};

/// The title's memory of a test alone in its process, where its coherent heaps lie.
const START: u64 = 0x1_9000_0000;
const LEN: u64 = 0x8000;

fn alone(name: &str) -> bool {
    if !crate::test_child::run_in_isolated_child_with(&format!("VSV_TEST_{}", name.to_uppercase()), &format!("draw::linux::named_copies_tests::{name}"), |_| ()) {
        return false;
    }
    let mut backend = MockDrawBackend::new();
    backend.makes_buffers = true;
    crate::backend::install_backend(Box::new(backend));
    crate::test_pages::map(START, LEN as usize, crate::test_pages::Access::Write);
    crate::titleviews::title_memory_view(START as usize, LEN as usize, 1, 0);
    true
}

fn object(start: u64, len: u64) -> std::sync::Arc<Object> {
    Object::new(start as usize, len as usize, 0, 0, Heap::Coherent, true, false)
}

/// The copy a list finds at `start`, held by the table alone: its first bytes have gone up.
fn used(start: u64) -> std::sync::Weak<crate::shadow::Shadow> {
    let copy = crate::shadow::find(start, 16).expect("a list uses it");
    assert!(crate::shadow::owned_sends_waiting());
    drop(crate::shadow::owned_sends(1));
    std::sync::Arc::downgrade(&copy)
}

const NOWHERE: CardAt = CardAt::NotMoved(HeapName::Coherent);

/// An object's copy has its name from the first use on, until it leaves its class or is released; each time the records are told.
#[test]
fn a_buffer_objects_copy_is_named_while_it_answers() {
    if !alone("a_buffer_objects_copy_is_named_while_it_answers") {
        return;
    }
    let told = crate::descriptor::cardrec::moves_told;
    let (start, len) = (START, 0x1000);
    for end in ["it leaves its class", "its release"] {
        let object = object(start, len);
        crate::shadow::register_object(object.clone());
        assert_eq!(card_of(start, 16), NOWHERE, "no copy before the first use");
        let before = told();
        let copy = crate::shadow::find(start, 16).expect("a list uses it");
        assert_eq!((card_of(start + 16, 16), told()), (CardAt::Copy(copy.gpu(start + 16)), before + 1));
        assert_eq!(card_of(start + len - 4, 8), NOWHERE, "past its end");
        assert_eq!((crate::shadow::find(start, 16).expect("again").id(), told()), (copy.id(), before + 1), "nothing moved");
        if end == "its release" { crate::shadow::let_go_object(&object) } else { object.leave(Leave::ShaderWrites) }
        assert_eq!(card_of(start, 16), NOWHERE, "{end}");
        assert!(told() > before + 1, "{end}: told");
        crate::shadow::let_go_object(&object);
    }
}

/// A buffer the title makes over a part of an object takes that part alone, and gives it back.
#[test]
fn an_object_keeps_its_name_beside_and_after_a_buffer_inside_it() {
    if !alone("an_object_keeps_its_name_beside_and_after_a_buffer_inside_it") {
        return;
    }
    let object = object(START, 0x1000);
    crate::shadow::register_object(object.clone());
    let copy = crate::shadow::find(START, 16).expect("a list uses it");
    crate::shadow::register(0x51, START + 0x100, 0x100);
    assert_eq!(card_of(START, 16), CardAt::Copy(copy.gpu(START)), "beside it");
    assert_eq!(card_of(START + 0x100, 16), NOWHERE, "a bind finds the inner one there, which has no name");
    assert_ne!(crate::shadow::find(START + 0x100, 16).expect("its own").id(), copy.id());
    crate::shadow::unregister(0x51, START + 0x100);
    assert_eq!(card_of(START + 0x100, 16), CardAt::Copy(copy.gpu(START + 0x100)), "and after it");
}

/// Whatever comes and goes, the records are told the copy a bind finds, or none.
#[test]
fn the_name_is_always_that_of_the_copy_a_bind_finds() {
    if !alone("the_name_is_always_that_of_the_copy_a_bind_finds") {
        return;
    }
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut random = |below: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % below
    };
    let mut objects: Vec<std::sync::Arc<Object>> = Vec::new();
    let mut buffers: Vec<(usize, u64, u64)> = Vec::new();
    let (mut named, mut nowhere, mut nested) = (0, 0, 0);
    for step in 0..4_000usize {
        let (start, len) = (START + random(LEN / 256 - 8) * 256, (1 + random(8)) * 256);
        match random(6) {
            0 | 1 => {
                crate::shadow::register(0x100 + step, start, len);
                buffers.push((0x100 + step, start, len));
            }
            2 => {
                let new = object(start, len);
                crate::shadow::register_object(new.clone());
                objects.push(new);
            }
            3 if !buffers.is_empty() => {
                let (resource, start, _) = buffers.swap_remove(random(buffers.len() as u64) as usize);
                crate::shadow::unregister(resource, start);
            }
            4 if !objects.is_empty() => {
                let gone = objects.swap_remove(random(objects.len() as u64) as usize);
                crate::shadow::let_go_object(&gone);
            }
            5 if !objects.is_empty() => objects[random(objects.len() as u64) as usize].leave(Leave::ShaderWrites),
            _ => {}
        }
        for _ in 0..4 {
            let (at, len) = (START + random(LEN - 0x400), 1 + random(0x300));
            let Some(copy) = crate::shadow::find(at, len) else { continue };
            let expected = if copy.fills_itself() && !copy.left_class() { CardAt::Copy(copy.gpu(at)) } else { NOWHERE };
            assert_eq!(card_of(at, len), expected, "step {step}, {at:#x}+{len:#x}");
            if expected == NOWHERE { nowhere += 1 } else { named += 1 }
            let inside = |b: &&(usize, u64, u64)| objects.iter().any(|o| o.start as u64 <= b.1 && b.1 + b.2 <= (o.start + o.len) as u64);
            nested += usize::from(buffers.iter().filter(inside).count() > 0);
        }
    }
    assert!(named > 500 && nowhere > 500 && nested > 500, "{named} named, {nowhere} not, {nested} with a buffer inside an object");
}

/// A list that begins behind the bind that replaced a copy fills its table from a record that names the copy still: it reads the copy to its end.
#[test]
fn a_copy_that_a_record_names_outlives_every_list_that_can_find_it() {
    use crate::descriptor::View;
    use crate::descriptor::cardrec::test_rig::{COPY, Rig};
    use crate::reclaim::HOST;
    if !alone("a_copy_that_a_record_names_outlives_every_list_that_can_find_it") {
        return;
    }
    let rig = Rig::new().installed();
    let lets_go = |serial| crate::reclaim::release(HOST.end(serial).ready);
    let view = View::Constant(START, 256);
    // The object leaves its class and a bind replaces the copy, the title releases it, or another buffer comes under its name.
    for (n, end) in ["it leaves its class", "its release", "a buffer in its place"].into_iter().enumerate() {
        let place = n as u32;
        let old = object(START, 0x1000);
        crate::shadow::register_object(old.clone());
        let alive = used(START);
        // Where the records of this test have it.
        let card = COPY + (n as u64) * 0x1_0000;
        let answers = |answer| *rig.card.odd.lock().unwrap() = Some((START, answer));
        answers(CardAt::Copy(card));
        rig.write(place, &view);
        rig.slot(place, &view, card);

        let mut next = None;
        match end {
            "it leaves its class" => {
                old.leave(Leave::ShaderWrites);
                crate::shadow::find(START, 16).expect("a bind makes another");
            }
            "its release" => crate::shadow::let_go_object(&old),
            _ => {
                next = Some(object(START, 0x800));
                crate::shadow::register_object(next.clone().unwrap());
            }
        }
        answers(NOWHERE);
        // The list begins now, and its table gets what the record says.
        let list = HOST.begin();
        crate::frame::reap();
        rig.slot(place, &view, card);
        assert!(alive.upgrade().is_some(), "{end}: before any submission");
        rig.submit();
        let record = rig.words(place);
        assert_eq!((record[2], record[4]), (0, 0), "a table filled from now on gets null, whatever lists may still pick");
        // The card's copy of the record lags: a list that begins now may read the old one there.
        rig.submit_behind(false);
        let second = HOST.begin();
        rig.submit_behind(false);
        rig.submit();
        let third = HOST.begin();
        assert_eq!(crate::shadow::leaving_now(), 0, "it has its ticket");
        lets_go(list);
        crate::frame::reap();
        assert!(alive.upgrade().is_some(), "{end}: the second list reads it still");
        lets_go(second);
        crate::frame::reap();
        assert!(alive.upgrade().is_none(), "{end}: the third one cannot find it");
        lets_go(third);
        crate::shadow::let_go_object(&old);
        next.iter().for_each(crate::shadow::let_go_object);
        (0..2).for_each(|_| rig.submit());
    }
}

#[test]
fn without_final_records_a_copy_goes_at_once() {
    if !alone("without_final_records_a_copy_goes_at_once") {
        return;
    }
    let old = object(START, 0x1000);
    crate::shadow::register_object(old.clone());
    let alive = used(START);
    old.leave(Leave::ShaderWrites);
    crate::shadow::find(START, 16).expect("a bind");
    assert!(alive.upgrade().is_none() && crate::shadow::leaving_now() == 0);
}
