use std::cell::RefCell;

use super::*;
use crate::resource::{Twin, test_begins_in, test_ends_in_place, test_release, test_show, test_texture_at, test_tried};
use crate::texevents::TestRefill;

const TARGET: u32 = 1;
const UNORDERED: u32 = 4;

fn flat(format: u32, flags: u32) -> [u32; 14] {
    let mut words = [0; 14];
    (words[0], words[4], words[6], words[7], words[8], words[9], words[12]) = (3, 64, 64, 1 << 16 | 1, format, 1, flags);
    words
}

fn srv(format: u32) -> [u32; 10] {
    [format, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0]
}

fn placed_view(unordered: bool, address: u64, resource: [u32; 14], format: u32) -> View {
    let mut desc = [0; 16];
    desc[..10].copy_from_slice(&if unordered { [format, 4, 0, 0, 0, 0, 0, 0, 0, 0] } else { srv(format) });
    (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
    View::Placed(unordered, resource, desc)
}

fn image(n: u32) -> Made {
    (Arc::new(HostTexture::test_image(ImageId::from_parts(n, 1))), None)
}

fn asked(view: &View, cell: Option<&Arc<ObjectCell>>, list: &mut dyn FnMut(Key)) -> String {
    match now(view, cell, &mut Look::new(list)) {
        Now::Show(shown) => format!("{:?}", shown.id()),
        Now::Keep(_) => "keep".into(),
        Now::NotMade => "not made".into(),
        Now::Gone(why) => format!("{why:?}"),
    }
}

fn answer(view: &View) -> (String, Vec<Key>) {
    let mut keys = Vec::new();
    let answer = asked(view, named_cell(view).as_ref(), &mut |key| keys.push(key));
    (answer, keys)
}

fn shows(n: u32) -> String {
    format!("{:?}", ShownId::Image(ImageId::from_parts(n, 1)))
}

fn id(object: This) -> Key {
    Key::Object(cell_of(object).expect("a texture has a cell").id())
}

#[test]
fn an_object_without_an_image_is_not_made_by_the_question() {
    const AT: u64 = 0x5_8000_0000;
    let target = test_texture_at(AT, &flat(42, TARGET | UNORDERED));
    let own = flat(67, 0);
    for view in [
        View::Shader(target as usize, None),
        View::Unordered(target as usize, 0, None),
        placed_view(true, AT, flat(42, UNORDERED), 42),
        placed_view(false, AT, own, 67),
        placed_view(false, AT, flat(28, 0), 28),
        placed_view(true, AT + 0x80_0000, flat(28, UNORDERED), 28),
    ] {
        assert_eq!(answer(&view).0, "not made", "{view:?}");
    }
    assert!(!test_tried(target), "its image was neither made nor refused");
    for (at, desc) in [(AT, own), (AT, flat(28, 0)), (AT + 0x80_0000, flat(28, UNORDERED))] {
        assert!(placed_cell(at, &desc).is_none(), "no texture is made for the view");
    }
    test_release(target);
}

/// A change that comes the moment its key is listed is in the answer: no state is read before its key is listed.
#[test]
fn every_state_is_listed_first_and_read_after() {
    const AT: u64 = 0x5_8100_0000;
    let object = test_texture_at(AT, &flat(28, UNORDERED));
    let view = View::Shader(object as usize, None);
    let cell = named_cell(&view);
    let answer = asked(&view, cell.as_ref(), &mut |key| {
        if key == id(object) && !test_tried(object) {
            test_show(object, image(0x8101));
        }
    });
    assert_eq!(answer, shows(0x8101));

    let writable = placed_view(true, AT, flat(28, UNORDERED), 28);
    // The place is asked twice, for the object and for a texture of the view's own; the object ends once.
    let mut standing = Some(object);
    let answer = asked(&writable, None, &mut |key| match key {
        Key::At(AT) => standing.take().into_iter().for_each(test_release),
        other => panic!("{other:?}: nothing lies there any more"),
    });
    assert_eq!(answer, "not made", "the object left with the key's listing, and no texture is made for the view");

    let later = RefCell::new(None);
    let answer = asked(&writable, None, &mut |key| {
        if key == Key::At(AT) && later.borrow().is_none() {
            let object = test_texture_at(AT, &flat(28, UNORDERED));
            test_show(object, image(0x8102));
            *later.borrow_mut() = Some(object);
        }
    });
    assert_eq!(answer, shows(0x8102));
    test_release(later.take().expect("made"));

    let (refill, streamed) = TestRefill::unsent(AT + 0x80_0000, 0x5_81F0_0000, ImageId::from_parts(0x8103, 1));
    let mut seen = Vec::new();
    assert_eq!(asked(&streamed, None, &mut |key| seen.push(key)), "keep");
    let upload = Key::Upload(TextureId::of(refill.hosted()));
    assert!(seen.contains(&Key::At(AT + 0x80_0000)) && seen.contains(&upload));
    let answer = asked(&streamed, None, &mut |key| {
        if key == upload {
            refill.hosted().set_sent(1);
        }
    });
    assert_eq!(answer, shows(0x8103));
}

#[test]
fn a_placed_view_over_an_object_is_listed_for_the_place_and_for_the_object() {
    const AT: u64 = 0x5_8200_0000;
    let light = test_texture_at(AT, &flat(42, UNORDERED));
    let (writes, reads) = (placed_view(true, AT, flat(42, UNORDERED), 42), placed_view(false, AT, flat(67, 0), 67));
    for view in [&writes, &reads] {
        assert_eq!(answer(view), ("not made".into(), vec![Key::At(AT), id(light)]));
    }
    test_show(light, image(0x8201));
    assert_eq!(answer(&writes).0, shows(0x8201));
    // Its image cannot be seen in the other format, so the view has a texture of its own, and both decide.
    let (answered, keys) = answer(&reads);
    assert_eq!(answered, "not made");
    assert!(keys.contains(&Key::At(AT)) && keys.contains(&id(light)));
    let own = crate::resource::texture_at(AT, &flat(67, 0)).expect("made for the view");
    test_show(own.this(), image(0x8202));
    let (answered, keys) = answer(&reads);
    assert_eq!(answered, shows(0x8202));
    assert!([Key::At(AT), id(light), id(own.this())].iter().all(|k| keys.contains(k)));
    test_release(light);
    assert_eq!(answer(&reads).0, "NoTexture(NoEntry)", "with no object there the view is the registry's");
}

#[test]
fn the_cell_of_an_ended_object_stays_gone_when_a_new_object_has_its_pointer() {
    const AT: u64 = 0x5_8300_0000;
    let old = test_texture_at(AT, &flat(28, UNORDERED));
    test_show(old, image(0x8301));
    let view = View::Unordered(old as usize, 0, None);
    let cell = named_cell(&view).expect("a texture");
    let held = Arc::downgrade(&host_image(&cell));
    assert_eq!(answer(&view).0, shows(0x8301));
    test_ends_in_place(old);
    crate::frame::reap();
    assert_eq!(asked(&view, Some(&cell), &mut |_| ()), "Ended");
    assert!(held.strong_count() <= 1, "at most the reaper has the image still, the cell does not");

    test_begins_in(old, AT, &flat(28, UNORDERED));
    test_show(old, image(0x8302));
    assert_eq!(asked(&view, Some(&cell), &mut |_| ()), "Ended", "the old number follows its own object");
    assert_eq!(answer(&view).0, shows(0x8302));
    assert_ne!(named_cell(&view).expect("a texture").id(), cell.id());
    test_release(old);
}

fn host_image(cell: &ObjectCell) -> Arc<HostTexture> {
    match cell.image() {
        CellImage::Made { made, .. } => made.0,
        _ => panic!("made"),
    }
}

#[test]
fn a_stencil_view_shows_the_image_that_holds_the_stencil() {
    const STENCIL: u32 = 47;
    let object = test_texture_at(0x5_8400_0000, &flat(45, 6));
    let twin = Twin::test_twin(image(0x8402).0, true, Some(image(0x8403).0));
    test_show(object, (image(0x8401).0, Some(Arc::clone(&twin))));
    let stencil = View::Shader(object as usize, Some(srv(STENCIL)));
    let depth = View::Shader(object as usize, Some(srv(46)));
    let today = |view: &View| format!("{:?}", ShownId::Image(crate::descriptor::host::TextureSide::of(view, false).image.expect("shown")));
    assert_eq!((answer(&stencil).0, today(&stencil)), (shows(0x8401), shows(0x8401)));
    twin.stencil.note_viewed();
    twin.stencil.note_shader_writes();
    assert_eq!(answer(&stencil).0, shows(0x8401), "lists from before may still run");
    twin.stencil.advance();
    assert_eq!((answer(&stencil).0, today(&stencil)), (shows(0x8402), shows(0x8402)));
    assert_eq!((answer(&depth).0, today(&depth)), (shows(0x8401), shows(0x8401)));
    assert_eq!(answer(&stencil).1.first(), Some(&id(object)), "the move notes the object");
    test_release(object);
}

#[test]
fn a_structure_is_listed_by_its_address() {
    let mut words = [0; 10];
    (words[1], words[4], words[5]) = (11, 0x8500_0000, 5);
    let (answered, keys) = answer(&View::Shader(0, Some(words)));
    assert_eq!((answered.as_str(), keys), ("NoRays", vec![Key::Structure(0x5_8500_0000)]));
}
