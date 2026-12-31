//! Every stop of a view against every stop of a change, and the cases the first version lost, on a set in small. Each runs in a process of its own: a changed key goes to the one set of records a process has.

use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::mpsc;

use vesuvite_gpu_abi::{AccelStructHandle, ImageId};

use super::stops::{Stop, hold_at};
use super::*;
use crate::descriptor::cardrec::numbers::NOT_MADE;
use crate::descriptor::cardrec::test_rig::{InSlot, Rig};
use crate::descriptor::test_gate::TestGate;
use crate::object::This;
use crate::resource::{HostTexture, Made, Twin, cell_of, test_release, test_show, test_texture_at, test_tried};
use crate::rt::stand;
use crate::texevents::TestRefill;

macro_rules! alone {
    ($name:ident, |$rig:ident| $body:block) => {
        #[test]
        fn $name() {
            if alone(module_path!(), stringify!($name)) {
                let $rig = &Rig::new().installed();
                $body
            }
        }
    };
}

mod behind;
mod ends;
mod named;
mod starved;
mod structures;
mod tables;
mod threads;
mod unshown;
mod versions;

const DEPTH: u32 = 2;
const UNORDERED: u32 = 4;
const HANDLE: u64 = crate::mips::HANDLE;

/// Whether this is the child that runs test `name` of module `module` alone.
fn alone(module: &str, name: &str) -> bool {
    let test = format!("{}::{name}", module.split_once("::").expect("a module of the crate").1);
    let child = crate::test_child::run_in_isolated_child_with("VSV_TEST_CARDREC_LINKS", &test, |_| ());
    if child {
        // A change that never comes would leave a gate waiting.
        std::thread::spawn(|| {
            let _: Option<()> = crate::test_child::within_waits(120, |one| {
                std::thread::sleep(one);
                None
            });
            eprintln!("the child test ran for 120 waits of a second: it waits for a note or a stop that never came");
            std::process::abort();
        });
    }
    child
}

fn flat(format: u32, flags: u32) -> [u32; 14] {
    let mut words = [0; 14];
    (words[0], words[4], words[6], words[7], words[8], words[9], words[12]) = (3, 64, 64, 1 << 16 | 1, format, 1, flags);
    words
}

fn srv(format: u32) -> [u32; 10] {
    [format, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0]
}

/// A placed writable view.
fn writes(address: u64, resource: [u32; 14]) -> View {
    let mut desc = [0; 16];
    (desc[0], desc[1], desc[10], desc[11]) = (resource[8], 4, address as u32, (address >> 32) as u32);
    View::Placed(true, resource, desc)
}

fn streamed(at: u64, n: u32) -> (TestRefill, View) {
    let (refill, view) = TestRefill::unsent(at, 0x5_BFF0_0000, id(n));
    refill.hosted().set_sent(1);
    (refill, view)
}

fn id(n: u32) -> ImageId {
    ImageId::from_parts(n, 1)
}

fn image(n: u32) -> Made {
    (Arc::new(HostTexture::test_image(id(n))), None)
}

fn shows(n: u32) -> Option<InSlot> {
    Some(InSlot::Image(ShownId::Image(id(n))))
}

fn cell(object: This) -> Key {
    Key::Object(cell_of(object).expect("a texture").id())
}

/// The records the marked places would send to the card now.
fn collected(rig: &Rig) -> Vec<(u32, u32)> {
    let mut sent = Vec::new();
    rig.all.places.collect(|_| true, |place, record| sent.push((place, record[4])));
    sent
}

/// For each place, the table filled now, the record, its mark and the number's word agree on what it shows, and nothing is lost.
#[track_caller]
fn agrees(rig: &Rig, places: &[(u32, Option<InSlot>)], what: &str) {
    let filled: Vec<u32> = places.iter().map(|&(place, _)| rig.filled(place)).collect();
    let sent = collected(rig);
    for (&slot, (place, shown)) in filled.iter().zip(places) {
        assert_eq!((slot != NULL_SLOT).then(|| rig.card.at(slot)).flatten(), *shown, "{what}: a table filled from place {place} now");
        assert_eq!(rig.recorded(*place), slot, "{what}: the view heap at {place}");
        assert_eq!(sent.iter().find(|(at, _)| at == place).map(|(_, slot)| *slot), Some(slot), "{what}: {place} is marked for the card with it");
    }
    let (lost, looked) = rig.all.test_lost();
    assert!(lost.is_empty() && looked > 0, "{what}: lost {lost:?} of {looked}");
}

/// A view, what changes the image it shows, and the image afterwards.
struct Subject {
    what: &'static str,
    view: View,
    change: Box<dyn Fn() + Send + Sync>,
    key: Key,
    before: Option<InSlot>,
    after: Option<InSlot>,
}

/// One of each: a streamed texture, a mip handle's next texture, an object, a placed view over an object, and a ray structure, in a process whose host traces rays (`empty`).
fn subjects(n: u32, empty: AccelStructHandle) -> [Subject; 5] {
    let at = 0x5_9000_0000 + (u64::from(n) << 24);
    let ids = 0x9000 + 16 * n;
    let (placed, streamed) = TestRefill::unsent(at, 0x5_9FF0_0000, id(ids));
    // Its drop takes the texture off its address and tells nobody.
    let placed: &TestRefill = Box::leak(Box::new(placed));
    let upload = Key::Upload(TextureId::of(placed.hosted()));
    let handle = HANDLE | 0x0001_0000_0000 | u64::from(0x700 + n);
    let (first, mip) = TestRefill::unsent(handle, 0x5_9FF0_0020, id(ids + 1));
    first.hosted().set_sent(1);
    let next = first.next(id(ids + 2));
    std::mem::forget(first);
    let made = |object: This, image: u32| {
        let object = object as usize;
        Box::new(move || test_show(object as This, self::image(image)))
    };
    let own = test_texture_at(at + 0x10_0000, &flat(28, UNORDERED));
    let under = test_texture_at(at + 0x20_0000, &flat(42, UNORDERED));
    let sent = Box::new(move || placed.hosted().set_sent(1));
    [
        Subject { what: "streamed", view: streamed, change: sent, key: upload, before: None, after: shows(ids) },
        Subject { what: "mip handle", view: mip, change: Box::new(next), key: Key::At(handle), before: shows(ids + 1), after: shows(ids + 2) },
        Subject { what: "object", view: View::Unordered(own as usize, 0, None), change: made(own, ids + 3), key: cell(own), before: None, after: shows(ids + 3) },
        Subject { what: "placed over an object", view: writes(at + 0x20_0000, flat(42, UNORDERED)), change: made(under, ids + 4), key: cell(under), before: None, after: shows(ids + 4) },
        Subject {
            what: "ray structure",
            view: structures::view(at),
            change: Box::new(move || stand::build_as(at, n)),
            key: Key::Structure(at),
            before: structures::is(empty),
            after: structures::is(stand::handle_in(n)),
        },
    ]
}

/// The view call stops at `stop`, and the change runs meanwhile: to its end, or, against a hold of C, up to the work-off that waits for it.
fn view_stops(rig: &Rig, place: u32, subject: &Subject, stop: Stop) {
    let (gate, resumed) = (TestGate::new(), AtomicBool::new(false));
    std::thread::scope(|scope| {
        let view = scope.spawn(|| {
            hold_at(stop, None, &gate);
            rig.write(place, &subject.view);
        });
        gate.wait_paused();
        let (noted, is_noted) = mpsc::channel();
        let (resumed, stopped) = (&resumed, stop == Stop::Answered);
        let change = scope.spawn(move || {
            (subject.change)();
            noted.send(()).unwrap();
            rig.all.work_off();
            assert!(!stopped || resumed.load(SeqCst), "{}: worked off inside the view's hold", subject.what);
        });
        is_noted.recv().expect("a change waits for nothing");
        if stopped {
            assert!(rig.all.test_held() && rig.all.notes.waiting() != 0, "{}: the change is noted and waits", subject.what);
            resumed.store(true, SeqCst);
        } else {
            change.join().unwrap();
        }
        gate.resume();
        view.join().unwrap();
    });
}

/// The change stops at `stop`, and the view call runs to its end meanwhile.
fn change_stops(rig: &Rig, place: u32, subject: &Subject, stop: Stop) {
    let gate = TestGate::new();
    std::thread::scope(|scope| {
        let change = scope.spawn(|| {
            hold_at(stop, (stop != Stop::WorkOff).then_some(subject.key), &gate);
            (subject.change)();
            rig.all.work_off();
        });
        gate.wait_paused();
        rig.write(place, &subject.view);
        // Whatever is noted is worked off now: a key noted before its state has no note left when the state comes.
        rig.all.work_off();
        gate.resume();
        change.join().unwrap();
    });
}

#[test]
fn every_stop_of_a_view_against_a_whole_change_and_the_other_way_round() {
    if !alone(module_path!(), "every_stop_of_a_view_against_a_whole_change_and_the_other_way_round") {
        return;
    }
    let memory: &'static mut [[u128; 2]] = Box::leak(vec![[0; 2]; 41].into_boxed_slice());
    let rig = Rig::over((memory.as_ptr() as u64).next_multiple_of(32), 40, 1024).installed();
    let empty = stand::rays();
    let mut cases = 0;
    let views = [Stop::BeforeHold, Stop::Answered, Stop::AfterHold].map(|stop| (true, Some(stop)));
    let changes = [None, Some(Stop::BeforeNote), Some(Stop::AfterNote), Some(Stop::WorkOff)].map(|stop| (false, stop));
    for (n, (of_view, stop)) in (0..).zip(views.into_iter().chain(changes)) {
        for subject in subjects(n, empty) {
            let what = format!("{}, {} stops at {stop:?}", subject.what, if of_view { "view" } else { "change" });
            let place = cases;
            match stop {
                Some(stop) if of_view => view_stops(&rig, place, &subject, stop),
                Some(stop) => change_stops(&rig, place, &subject, stop),
                None => {
                    rig.write(place, &subject.view);
                    assert_eq!(rig.seen(place), subject.before, "{what}");
                    (subject.change)();
                    rig.all.work_off();
                }
            }
            agrees(&rig, &[(place, subject.after.clone())], &what);
            let by_object = matches!(subject.key, Key::Object(_));
            assert_eq!(rig.all.fill_may_wait(rig.recorded(place)), by_object, "{what}: only an object's fill is queued apart");
            cases += 1;
        }
    }
    assert_eq!(cases, 7 * 5);
    rig.settle();
    rig.all_given_back();
}

#[test]
fn a_change_under_each_lock_of_its_caller_waits_for_no_work_off() {
    if !alone(module_path!(), "a_change_under_each_lock_of_its_caller_waits_for_no_work_off") {
        return;
    }
    let rig = Rig::new().installed();
    const AT: u64 = 0x5_A000_0000;
    let target = test_texture_at(AT, &flat(42, UNORDERED)) as usize;
    let addressed = test_texture_at(AT + 0x100_0000, &flat(28, 0)) as usize;
    let waiting = test_texture_at(AT + 0x300_0000, &flat(28, 0)) as usize;
    let own = flat(28, UNORDERED);
    // The lock is held at the note, and a question about the view beside it needs the same lock.
    type Change = (&'static str, Key, View, Box<dyn Fn() + Send + Sync>);
    let changes: [Change; 4] = [
        ("TARGETS_AT", Key::At(AT), writes(AT, flat(42, UNORDERED)), Box::new(move || test_release(target as This))),
        ("ADDRESSED", Key::At(AT + 0x100_0000), placed_srv(AT + 0x100_0000), Box::new(move || test_release(addressed as This))),
        ("PLACED_TEXTURES", Key::At(AT + 0x200_0000), writes(AT + 0x200_0000, own), Box::new(move || {
            assert!(crate::resource::texture_at(AT + 0x200_0000, &own).is_some());
        })),
        ("TEXTURES", cell(waiting as This), View::Shader(waiting, None), Box::new(move || {
            assert!(!crate::resource::host_copy_stated(waiting as This) && test_tried(waiting as This), "refused, with no backend");
        })),
    ];
    for (place, (lock, key, view, change)) in (0..).zip(&changes) {
        rig.write(place, view);
        let gate = TestGate::new();
        std::thread::scope(|scope| {
            let changing = scope.spawn(|| {
                hold_at(Stop::BeforeNote, Some(*key), &gate);
                change();
                rig.all.work_off();
            });
            gate.wait_paused();
            // Asks the view's question, for which it may have to wait until the change lets its lock go.
            rig.all.notes.note(*key);
            let asking = scope.spawn(|| rig.all.work_off());
            gate.resume();
            changing.join().unwrap_or_else(|_| panic!("{lock}"));
            asking.join().unwrap_or_else(|_| panic!("{lock}"));
        });
        assert!(rig.all.notes.waiting() == 0);
        let (lost, looked) = rig.all.test_lost();
        assert!(lost.is_empty() && looked == place as usize + 1, "{lock}: {lost:?} of {looked}");
    }
    rig.settle();
    rig.all_given_back();
}

/// A shader view placed over a texture the title made at an address.
fn placed_srv(address: u64) -> View {
    let mut desc = [0; 16];
    desc[..10].copy_from_slice(&srv(28));
    (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
    View::Placed(false, flat(28, 0), desc)
}
