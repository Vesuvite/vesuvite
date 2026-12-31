//! Views that shaders pick from the view heap by index, with no table that names them: nobody asks for their images, so the title's own calls have them made.

use super::answers::{flat, placed, srv, uav};
use super::linked::{records, shows};
use super::*;
use crate::descriptor::cardrec::test_rig::Rig;
use crate::descriptor::{copy_simple, create_placed_srv, create_placed_uav, create_srv, create_uav, make_waiting, test_write};
use crate::object::This;
use crate::resource::{host_side, host_waits, test_mark_evented, test_release, test_texture_at, test_tried};
use crate::texevents::{object_told, object_unmapped};

const DEPTH: u32 = 2;
const UNORDERED: u32 = 4;
const NULL: This = std::ptr::null();

/// A texture the title fills, with nothing on the host yet.
fn filled() -> This {
    let texture = test_texture_at(SMALL.title_memory() as u64, &SMALL.resource());
    test_mark_evented(texture);
    assert!(crate::resource::title_fills(texture) && host_waits(texture) && !object_told(texture));
    texture
}

fn words() -> [u32; 10] {
    let View::Placed(_, _, desc) = SMALL.view(0, 0) else { unreachable!() };
    *desc.first_chunk().unwrap()
}

fn parts(view: View) -> ([u32; 14], [u32; 16]) {
    let View::Placed(_, resource, desc) = view else { unreachable!() };
    (resource, desc)
}

/// The view at `place` shows `texture`'s image, whose fill is queued for this submission.
#[track_caller]
fn is_shown(rig: &Rig, place: u32, texture: This) {
    assert!(test_tried(texture), "its host copy is made");
    assert_eq!(crate::texevents::take_objects().len(), 1, "and filled from the statement, once");
    rig.all.point_2();
    assert_eq!(rig.seen(place), shows(host_side(texture).expect("made").0.image));
}

alone!(a_texture_the_title_fills_is_made_by_the_statement_behind_its_view, |sim, host| {
    let _ = host;
    let rig = &records(sim);
    let (texture, elsewhere) = (filled(), filled());
    create_srv(NULL, texture, &words(), rig.handle(1));
    make_waiting();
    rig.all.point_2();
    assert!(host_waits(texture) && rig.seen(1).is_none(), "nothing is stated, and null reads the zeros a copy would hold");
    object_unmapped(elsewhere);
    make_waiting();
    assert!(object_told(elsewhere) && host_waits(elsewhere), "no view, no copy");
    object_unmapped(texture);
    is_shown(rig, 1, texture);
    assert!(rig.all.test_lost().0.is_empty());
});

alone!(a_texture_the_title_fills_is_made_by_the_view_behind_its_statement, |sim, host| {
    let _ = host;
    let rig = &records(sim);
    let texture = filled();
    object_unmapped(texture);
    make_waiting();
    assert!(object_told(texture) && host_waits(texture));
    create_srv(NULL, texture, &words(), rig.handle(1));
    assert!(host_waits(texture), "the title's call makes no copy");
    make_waiting();
    is_shown(rig, 1, texture);

    let copied = filled();
    object_unmapped(copied);
    assert!(test_write(rig.handle(40), View::Shader(copied as usize, Some(words()))));
    make_waiting();
    assert!(host_waits(copied), "that write told nobody");
    copy_simple(NULL, 1, rig.handle(2), rig.handle(40), 0);
    make_waiting();
    is_shown(rig, 2, copied);
    assert!(rig.all.test_lost().0.is_empty());
});

alone!(a_view_that_is_gone_by_the_submission_has_nothing_made, |sim, host| {
    let _ = host;
    let rig = &records(sim);
    let [over, ended] = [(); 2].map(|()| {
        let texture = filled();
        object_unmapped(texture);
        texture
    });
    create_srv(NULL, over, &words(), rig.handle(1));
    create_srv(NULL, NULL, std::ptr::null(), rig.handle(1));
    create_srv(NULL, ended, &words(), rig.handle(2));
    let copied = filled();
    object_unmapped(copied);
    assert!(test_write(rig.handle(40), View::Shader(copied as usize, Some(words()))));
    copy_simple(NULL, 1, rig.handle(3), rig.handle(40), 0);
    test_release(copied);
    test_release(ended);
    make_waiting();
    assert!(host_waits(over));
    assert!(crate::texevents::take_objects().is_empty());
});

alone!(a_view_placed_over_a_title_texture_has_its_image_made_in_the_call, |sim, host| {
    let _ = host;
    let rig = &records(sim);
    let texture = filled();
    let at = crate::resource::texture_memory(texture).unwrap().0 as u64;
    let (resource, desc) = parts(SMALL.view(at, 0));
    create_placed_srv(NULL, &resource, &desc, rig.handle(1));
    rig.all.point_2();
    let own = crate::resource::texture_at(at, &crate::resource::placed_desc_key(&resource)).expect("made for the view");
    assert!(test_tried(own.this()) && host_waits(texture));
    assert_eq!(rig.seen(1), shows(host_side(own.this()).expect("made").0.image));

    // Written as R32_UINT and read as R9G9B9E5, which its own image can be seen as.
    let light = test_texture_at(0x5_D900_0000, &flat(42, UNORDERED));
    let (resource, desc) = parts(placed(false, 0x5_D900_0000, flat(67, 0), srv(67)));
    create_placed_srv(NULL, &resource, &desc, rig.handle(3));
    assert!(host_waits(light), "the call holds nothing of the title's texture");
    make_waiting();
    rig.all.point_2();
    assert!(test_tried(light));
    assert_eq!(rig.seen(3), shows(host_side(light).expect("made").0.image));

    // It is gone by the submission, and no view was written since: null, said and counted.
    assert_eq!(crate::descriptor::READ_NOT_MADE.get(), 0);
    let gone = test_texture_at(0x5_D910_0000, &flat(42, UNORDERED));
    let (resource, desc) = parts(placed(false, 0x5_D910_0000, flat(67, 0), srv(67)));
    create_placed_srv(NULL, &resource, &desc, rig.handle(4));
    test_release(gone);
    make_waiting();
    rig.all.point_2();
    assert_eq!((rig.seen(4), crate::descriptor::READ_NOT_MADE.get()), (None, 1));
    assert!(rig.all.test_lost().0.is_empty());
});

alone!(a_writable_placed_view_makes_and_marks_nothing_at_its_write_and_is_counted, |sim, host| {
    let _ = host;
    let rig = &records(sim);
    let deep = flat(45, DEPTH | UNORDERED);
    let depth = test_texture_at(0x5_D820_0000, &deep);
    let (resource, desc) = parts(placed(true, 0x5_D820_0000, deep, uav(46)));
    create_placed_uav(NULL, &resource, &desc, rig.handle(1));
    copy_simple(NULL, 1, rig.handle(2), rig.handle(1), 0);
    make_waiting();
    rig.all.point_2();
    assert_eq!((host_waits(depth), rig.seen(1), rig.seen(2)), (true, None, None), "its first use other than by index makes it");
    assert_eq!(crate::descriptor::WRITTEN_WITHOUT.get(), 2);
    let twin = host_side(depth).expect("made").1.expect("a twin");
    assert_eq!(twin.test_asked(), [false; 2], "no view of it is shown yet");
    rig.all.point_2();
    assert!(rig.seen(1).is_some() && rig.seen(1) == rig.seen(2));
    assert_eq!((twin.test_asked(), crate::resource::SHOWN_UNTOLD.get()), ([false; 2], 1), "only a bind that uses it tells the twin");
});

alone!(a_slot_that_writes_a_twin_marks_it_for_the_titles_barriers, |sim, host| {
    let _ = host;
    let rig = &records(sim);
    for (n, format, words, asked, viewed) in [(1, 45, uav(46), [true, true], false), (2, 45, uav(47), [true, false], true), (3, 40, uav(41), [true, false], false)] {
        let texture = test_texture_at(0x5_DA00_0000 + (u64::from(n) << 24), &flat(format, DEPTH | UNORDERED));
        create_uav(NULL, texture, NULL, &words, rig.handle(n));
        assert!(host_waits(texture), "the host writes it: its first use makes it");
        let twin = host_side(texture).expect("made").1.expect("a twin");
        assert_eq!((twin.test_asked(), twin.stencil.viewed()), ([false; 2], false));
        rig.all.point_2();
        assert!(rig.seen(n).is_some());
        assert_eq!((twin.test_asked(), twin.stencil.viewed()), (asked, viewed), "format {format}, seen as {}", words[0]);
    }
});

// The steps of a release and of a making that found the object in the table just before, in the order that leaves the image behind the end.
alone!(an_image_made_as_its_object_ends_is_shown_by_no_view_and_goes_with_the_object, |sim, host| {
    let _ = host;
    use crate::resource::{CellImage, HOST_TEXTURES, cell_of, test_begins_to_end};
    let rig = &records(sim);
    let alive = || HOST_TEXTURES[0].load(Ordering::Relaxed);
    let before = alive();
    let texture = test_texture_at(0x5_DC00_0000, &flat(28, UNORDERED));
    create_srv(NULL, texture, &srv(28), rig.handle(1));
    let cell = cell_of(texture).expect("a texture");
    test_begins_to_end(texture);
    assert!(host_side(texture).is_none() && test_tried(texture), "made, and for nobody");
    assert!(matches!(cell.image(), CellImage::Ended));
    assert_eq!(alive(), before + 1, "it waits for the rest of the release");
    rig.settle();
    assert_eq!(rig.seen(1), None);
    test_release(texture);
    rig.settle();
    assert_eq!((rig.seen(1), alive()), (None, before));
    assert!(matches!(cell.image(), CellImage::Ended));
    assert!(rig.all.test_lost().0.is_empty());

    // A refusal comes too late as well.
    sim.objects.store(false, Ordering::Relaxed);
    let refused = test_texture_at(0x5_DC10_0000, &flat(28, UNORDERED));
    let cell = cell_of(refused).expect("a texture");
    test_begins_to_end(refused);
    assert!(host_side(refused).is_none());
    assert!(matches!(cell.image(), CellImage::Ended));
});

alone!(a_view_with_no_image_is_counted_once_as_lists_that_pick_are_submitted, |sim, host| {
    let _ = host;
    let rig = &records(sim);
    crate::test_log::listen();
    let counted = || crate::descriptor::cardrec::report::NULL_FOR_PICKS.get();
    let texture = test_texture_at(0x5_DB00_0000, &flat(28, UNORDERED));
    create_uav(NULL, texture, NULL, &uav(28), rig.handle(1));
    rig.all.point_2();
    assert_eq!(counted(), 0, "no list picks");
    let submitted = |picks: bool| {
        rig.all.point_2();
        if picks {
            crate::descriptor::cardrec::count_nulls_for_picks();
        }
        counted()
    };
    assert_eq!((submitted(false), submitted(true), submitted(true)), (0, 1, 1), "once");
    let said = crate::test_log::lines_with("may pick by index has no image");
    assert!(said.len() == 1 && said[0].contains(&0x5_DB00_0000u64.to_string()) && said[0].contains("format=28"), "{said:?}");
    // Another view of it, which then gets its image.
    create_srv(NULL, texture, &srv(28), rig.handle(2));
    assert_eq!(submitted(true), 2);
    // Far too few for the rule of 64: each is counted, but not one written over before the submission.
    (100..100 + 20).for_each(|n| create_srv(NULL, texture, &srv(28), rig.handle(n % 40 + 3)));
    create_srv(NULL, NULL, std::ptr::null(), rig.handle(100 % 40 + 3));
    copy_simple(NULL, 1, rig.handle(60), rig.handle(2), 0);
    assert_eq!(submitted(true), 2 + 19, "the copy shows a view that was counted");
    assert!(host_side(texture).is_some());
    create_srv(NULL, texture, &srv(28), rig.handle(3));
    assert_eq!(submitted(true), 21);

    // A long loading that sends no list that picks: one entry for a view that stands, whatever was written there before.
    let texture = test_texture_at(0x5_DB10_0000, &flat(28, UNORDERED));
    for n in 0..10_000 {
        create_srv(NULL, texture, &srv(28), rig.handle(1 + n % 8));
        assert!(rig.all.test_cold() <= 1024, "{n}");
    }
    assert_eq!(submitted(true), 21 + 8);
    assert_eq!(rig.all.test_cold(), 0);

    // What they were, and what became of them. One of the eight is written over; of the rest nobody makes the image.
    create_srv(NULL, NULL, std::ptr::null(), rig.handle(1));
    let unstated = filled();
    create_srv(NULL, unstated, &words(), rig.handle(50));
    let (resource, desc) = parts(placed(true, 0x5_DB20_0000, flat(28, UNORDERED), uav(28)));
    create_placed_uav(NULL, &resource, &desc, rig.handle(51));
    let gone = test_texture_at(0x5_DB30_0000, &flat(28, UNORDERED));
    create_srv(NULL, gone, &srv(28), rig.handle(52));
    assert_eq!(submitted(true), 32);
    object_unmapped(unstated);
    test_release(gone);
    rig.all.point_2();
    assert_eq!(
        crate::descriptor::cardrec::report::nulls_line_for_test(),
        "null_for_picks=32 [still_null=8 got_image=22 went_null=2; of them title_fills_never_stated_read=1(still=0 got=1 went=0) \
         host_writes_no_first_use_read=29(still=7 got=20 went=2) host_writes_no_first_use_write=1(still=0 got=1 went=0) placed_write=1(still=1 got=0 went=0)]"
    );
});

/// `D3D12_BARRIER_GROUP` and `D3D12_TEXTURE_BARRIER`.
#[repr(C)]
struct Group(u32, u32, *const Entry);
#[repr(C)]
struct Entry {
    sync: [u32; 2],
    access: [u32; 2],
    layout: [u32; 2],
    resource: usize,
    sub: [u32; 6],
    flags: [u32; 2],
}

/// The title's barriers of the whole `texture` on `list`, from its draws to shaders that write it and back; whether the second one brings anything into it.
fn brought_back(sim: Sim, list: &crate::host::HostList, texture: This) -> bool {
    use vesuvite_gpu_abi::{BarrierAccess, BarrierLayout, BarrierSync};
    let draws = (BarrierSync::DEPTH_STENCIL.0, BarrierAccess::DEPTH_STENCIL_WRITE.0, BarrierLayout::DEPTH_STENCIL_WRITE.0);
    let shaders = (BarrierSync::ALL_SHADING.0, BarrierAccess::UNORDERED_ACCESS.0, BarrierLayout::UNORDERED_ACCESS.0);
    for (from, to) in [(draws, shaders), (shaders, draws)] {
        sim.take_calls();
        let entry = Entry { sync: [from.0, to.0], access: [from.1, to.1], layout: [from.2, to.2], resource: texture as usize, sub: [u32::MAX, 0, 0, 0, 0, 0], flags: [0; 2] };
        crate::barriers::title_groups(list, 1, std::ptr::from_ref(&Group(1, 1, &raw const entry)).cast());
    }
    let image = host_side(texture).expect("made").0.image;
    sim.take_calls().iter().any(|call| match call {
        Call::Copy { dst: TextureCopyLocation::SubresourceIndex { image: dst, .. }, .. } => *dst == image,
        Call::Other(name) => *name == "cmd_draw_depth_plane",
        _ => false,
    })
}

// The image comes by another use, a submission shows the view, and the title takes the texture to shaders and back with nothing drawn through the view.
alone!(a_placed_view_nobody_writes_through_brings_no_twin_over_the_depth, |sim, host| {
    let _ = host;
    let rig = &records(sim);
    let deep = flat(45, DEPTH | UNORDERED);
    let mut n = 0;
    for (plane, words) in [("depth", uav(46)), ("stencil", uav(47))] {
        for by_object in [false, true] {
            n += 1;
            let at = 0x5_E000_0000 + (u64::from(n) << 24);
            let texture = test_texture_at(at, &deep);
            if by_object {
                create_uav(NULL, texture, NULL, &words, rig.handle(n));
            } else {
                let (resource, desc) = parts(placed(true, at, deep, words));
                create_placed_uav(NULL, &resource, &desc, rig.handle(n));
            }
            assert!(host_side(texture).is_some(), "as a clear of it does");
            rig.all.point_2();
            assert!(rig.seen(n).is_some(), "the view is there for a shader that picks it");
            let list = crate::host::HostList::new(CmdListHandle::from_parts(0x7300 + n, 1));
            assert_eq!(brought_back(sim, &list, texture), by_object, "{plane}, a view of the object: {by_object}, which tells the twin as on base-3");
        }
    }
});
