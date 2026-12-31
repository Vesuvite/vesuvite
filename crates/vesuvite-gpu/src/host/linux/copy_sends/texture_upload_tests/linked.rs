//! Image numbers (`cardrec`) on real drains, makings, evictions and twins: the notes are where the states are written.

use super::answers::{flat, placed, srv, uav};
use super::lost_slots::{send_with, view_heap, write};
use super::*;
use crate::descriptor::cardrec::now::{Key, ShownId, named_cell};
use crate::descriptor::cardrec::test_rig::stops::{Stop, hold_at};
use crate::descriptor::cardrec::test_rig::{InSlot, Rig};
use crate::descriptor::test_gate::TestGate;
use crate::descriptor::test_write;
use crate::resource::{evict_placed, host_side, test_mark_evented, test_texture_at, tracked_stencil};

const DEPTH: u32 = 2;
const UNORDERED: u32 = 4;
const SUBMISSION: u64 = 1;

/// The process's records, over a view heap today's path knows as well.
pub(super) fn records(sim: Sim) -> Rig {
    sim.objects.store(true, Ordering::Relaxed);
    Rig::over(view_heap(64), 64, 1 << 12).installed()
}

fn loaded(texture: usize) -> u64 {
    crate::mips::hand_out_loaded(&crate::mips::Loaded {
        texture,
        desc: SMALL.resource(),
        memory: SMALL.title_memory(),
        size: SMALL.title_bytes() as u64,
        row_prefix_len: 0,
    })
}

pub(super) fn shows(image: ImageId) -> Option<InSlot> {
    Some(InSlot::Image(ShownId::Image(image)))
}

alone!(view_written_while_the_drain_sends_its_upload, |sim, host| {
    let rig = &records(sim);
    let early = loaded(0x2000);
    let object = test_texture_at(early, &SMALL.resource());
    let View::Placed(_, _, desc) = SMALL.view(early, 0) else { unreachable!() };
    assert!(test_write(rig.handle(4), View::Shader(object as usize, desc.first_chunk().copied())));
    // The view of place 3 is answered and holds the lock while the drain sends its texture: the drain waits for nothing.
    let gate = TestGate::new();
    let mut late = 0;
    std::thread::scope(|scope| {
        let view = scope.spawn(|| {
            hold_at(Stop::Answered, None, &gate);
            write(rig.handle(3), early);
        });
        gate.wait_paused();
        host.mips_send(SUBMISSION);
        gate.resume();
        view.join().unwrap();
    });
    send_with(host, || {
        write(rig.handle(1), early);
        late = loaded(0x3000);
        write(rig.handle(2), late);
    });
    rig.all.point_2();
    let sent = shows(shown(SMALL, early, 0).1);
    for place in [1, 3, 4] {
        assert_eq!(rig.seen(place), sent, "place {place}");
    }
    assert!(!rig.all.fill_may_wait(rig.recorded(4)), "the object's image is the handle's, and its copy is on the queue");
    assert_eq!(rig.seen(2), None, "its copy is not on the queue");
    send_with(host, || ());
    rig.all.point_2();
    assert_eq!(rig.seen(2), shows(shown(SMALL, late, 0).1));
    assert!(rig.all.test_lost().0.is_empty());
});

alone!(a_writable_view_whose_texture_is_evicted_keeps_its_image_until_a_fill_asks, |sim, host| {
    let _ = host;
    let rig = &records(sim);
    let at = 0x5_D000_0000;
    let desc = flat(28, UNORDERED);
    assert!(test_write(rig.handle(1), placed(true, at, desc, uav(28))));
    let image = || host_side(crate::resource::texture_at(at, &desc).expect("made").this()).expect("an image").0.image;
    assert_eq!(rig.seen(1), None, "nothing is made for a view alone");
    let slot = rig.filled(1);
    let first = image();
    assert_eq!((rig.card.at(slot), rig.seen(1)), (shows(first), shows(first)), "the fill has it made, as today's bind");
    assert_eq!(evict_placed(at, at + 0x1_0000), 1);
    for _ in 0..4 {
        rig.settle();
    }
    assert_eq!((rig.recorded(1), rig.seen(1)), (slot, shows(first)), "no texture is there, and no fill has asked");
    let next = rig.filled(1);
    assert_ne!(image(), first);
    assert_eq!((rig.card.at(next), rig.seen(1)), (shows(image()), shows(image())));
    rig.settle();
    assert_eq!(rig.card.at(slot), None);
    assert!(rig.all.test_lost().0.is_empty());
});

alone!(a_version_whose_image_is_evicted_is_looked_at_again_and_has_the_image_made, |sim, host| {
    let _ = host;
    use crate::descriptor::cardrec::{TableNote, note};
    let rig = &records(sim);
    const TABLE: u32 = 32;
    crate::tablefill::test_tables::persistent_table(crate::tablefill::test_tables::layout(1, [&[], &[0], &[]]), rig.handle(TABLE));
    let at = 0x5_D400_0000;
    let desc = flat(28, UNORDERED);
    assert!(test_write(rig.handle(1), placed(true, at, desc, uav(28))));
    crate::descriptor::copy_simple(std::ptr::null(), 1, rig.handle(TABLE), rig.handle(1), 0);
    let bind = || {
        let TableNote::Version(version) = note(rig.handle(TABLE)) else { panic!("no version") };
        version
    };
    let shown = || rig.card.at(bind().records()[0][4]);
    let image = || host_side(crate::resource::texture_at(at, &desc).expect("made").this()).expect("an image").0.image;
    assert_eq!(shown(), shows(image()));
    let first = image();
    // That bind had the image made, which is a move behind its look. The one after it serves again.
    assert!(Arc::ptr_eq(&bind(), &bind()));
    assert_eq!(evict_placed(at, at + 0x1_0000), 1);
    // The slot is the one it was: only that a fill must ask is new.
    assert_eq!(shown(), shows(image()));
    assert_ne!(image(), first);
    assert!(rig.all.test_lost().0.is_empty());
});

alone!(a_view_with_a_texture_of_its_own_beside_an_object_shows_it_once_a_fill_made_it, |sim, host| {
    let _ = host;
    let rig = &records(sim);
    let at = 0x5_D300_0000;
    test_texture_at(at, &flat(42, UNORDERED));
    let mut half = flat(67, 0);
    half[6] = 32;
    assert!(test_write(rig.handle(1), placed(false, at, half, srv(67))));
    rig.filled(1);
    let own = crate::resource::texture_at(at, &half).expect("made by the fill");
    assert_eq!(rig.seen(1), shows(host_side(own.this()).expect("an image").0.image));
    assert!(rig.all.test_lost().0.is_empty());
});

alone!(an_image_a_fill_makes_has_its_upload_queued_by_the_time_the_table_names_it, |sim, host| {
    let _ = host;
    let rig = &records(sim);
    let object = test_texture_at(SMALL.title_memory() as u64, &SMALL.resource());
    test_mark_evented(object);
    // The title wrote its texels before anything showed it.
    crate::texevents::object_mapped(object);
    crate::texevents::object_unmapped(object);
    let View::Placed(_, _, desc) = SMALL.view(0, 0) else { unreachable!() };
    assert!(test_write(rig.handle(1), View::Shader(object as usize, desc.first_chunk().copied())));
    assert!(rig.seen(1).is_none() && crate::texevents::take_objects().is_empty());
    let slot = rig.filled(1);
    let image = host_side(object).expect("made by the fill").0.image;
    assert_eq!((rig.card.at(slot), rig.seen(1)), (shows(image), shows(image)));
    let queued: Vec<ImageId> = crate::texevents::take_objects().iter().map(|upload| upload.host.image).collect();
    assert_eq!(queued, [image]);
    assert!(rig.all.fill_may_wait(slot), "its place waits for the submission that takes the upload");
});

alone!(an_image_made_under_its_objects_lock_is_only_noted, |sim, host| {
    let _ = host;
    let rig = &records(sim);
    let object = test_texture_at(0x5_D100_0000, &flat(28, UNORDERED)) as usize;
    let view = View::Shader(object, Some(srv(28)));
    assert!(test_write(rig.handle(1), view.clone()));
    let key = Key::Object(named_cell(&view).expect("a texture").id());
    let gate = TestGate::new();
    std::thread::scope(|scope| {
        // The making of the image, under its object's lock, is about to note it.
        let (at, gate_there) = (object as usize, &gate);
        let making = scope.spawn(move || {
            hold_at(Stop::BeforeNote, Some(key), gate_there);
            assert!(host_side(at as _).is_some());
        });
        gate.wait_paused();
        scope.spawn(|| rig.settle()).join().expect("both points need no lock of the making");
        gate.resume();
        making.join().unwrap();
    });
    rig.all.point_2();
    assert_eq!(rig.seen(1), shows(host_side(object as crate::object::This).expect("made").0.image));
    assert!(rig.all.fill_may_wait(rig.recorded(1)), "an object's own fill may be queued");
    assert!(rig.all.test_lost().0.is_empty());
});

alone!(the_stencil_of_a_real_texture_takes_its_views_along, |sim, host| {
    let _ = host;
    let rig = &records(sim);
    let object = test_texture_at(0x5_D200_0000, &flat(45, DEPTH | UNORDERED));
    assert!(test_write(rig.handle(1), View::Shader(object as usize, Some(srv(47)))));
    assert!(test_write(rig.handle(2), placed(false, 0x5_D200_0000, flat(45, DEPTH | UNORDERED), srv(47))));
    rig.filled(1);
    let (copy, twin) = tracked_stencil(object).expect("a depth texture with a twin");
    assert_eq!(rig.seen(1), shows(copy.image));
    twin.stencil.note_viewed();
    twin.stencil.note_shader_writes();
    twin.stencil.advance();
    assert_eq!(rig.seen(1), shows(twin.colour.image));
    assert!(rig.all.test_lost().0.is_empty());
});

alone!(a_stencil_view_answered_just_ahead_of_the_move_shows_the_twin_behind_it, |sim, host| {
    let _ = host;
    let rig = &records(sim);
    let object = test_texture_at(0x5_D600_0000, &flat(45, DEPTH | UNORDERED));
    assert!(test_write(rig.handle(1), View::Shader(object as usize, Some(srv(47)))));
    rig.filled(1);
    let (copy, twin) = tracked_stencil(object).expect("a depth texture with a twin");
    twin.stencil.note_viewed();
    twin.stencil.note_shader_writes();
    // Another view than the first, so it is asked for by itself.
    let mut late = srv(47);
    late[2] = 0x168a;
    let late = View::Shader(object as usize, Some(late));
    let gate = TestGate::new();
    std::thread::scope(|scope| {
        let held = &gate;
        let view = scope.spawn(move || {
            hold_at(Stop::Answered, None, held);
            assert!(test_write(rig.handle(2), late));
        });
        gate.wait_paused();
        assert!(!twin.stencil.shows_twin(), "it was answered with the depth image");
        let moving = scope.spawn(|| twin.stencil.advance());
        let start = std::time::Instant::now();
        while !twin.stencil.shows_twin() && start.elapsed().as_secs() < 10 {
            std::thread::yield_now();
        }
        let begun = twin.stencil.shows_twin();
        gate.resume();
        view.join().unwrap();
        moving.join().unwrap();
        assert!(begun, "the move began while the view was held");
    });
    assert_ne!(copy.image, twin.colour.image);
    let on_twin = shows(twin.colour.image);
    assert_eq!((rig.seen(1), rig.seen(2)), (on_twin.clone(), on_twin));
    assert!(rig.all.test_lost().0.is_empty());
});
