use vesuvite_gpu_abi::address_map::WINDOWS;
use vesuvite_gpu_abi::{HostAspects, ImageId, ImageShape};

use super::*;
use crate::resource::{HostTexture, Twin};

fn image(n: u32) -> Arc<HostTexture> {
    let shape = ImageShape { mips: 1, layers: 1, guest_planes: 2, host_aspects: HostAspects::DepthStencil, split_ds_layouts: false };
    HostTexture::test_with_shape(ImageId::from_parts(n, 1), shape, crate::barriers::LAYOUT_COMMON)
}

/// A shader view of the stencil plane.
fn stencil() -> [u32; 10] {
    let mut words = [0; 10];
    (words[1], words[4], words[6]) = (4, 1, 1);
    words
}

#[test]
fn only_memory_outside_the_titles_windows_is_a_copy() {
    for at in [ROOM.at, ROOM.end() - 1, vesuvite_gpu_abi::view_record::ZEROS.at].into_iter().chain(WINDOWS.iter().map(|window| window.1.at)) {
        assert!(!in_a_copy(at), "{at:#x}");
    }
    for at in [ROOM.at - 1, ROOM.end(), 0x7_0000_0000] {
        assert!(in_a_copy(at), "{at:#x}");
    }
}

/// A table filled while the twin held the stencil keeps showing the twin, wherever the stencil is by the bind, and the other way round.
#[test]
fn a_stencil_that_moved_after_the_fill_is_used_where_the_table_shows_it() {
    let (depth, colour) = (image(0x7e70), image(0x7e71));
    let twin = Twin::test_twin(Arc::clone(&colour), true, None);
    let made = (Arc::clone(&depth), Some(Arc::clone(&twin)));
    let view = View::Shader(0, Some(stencil()));
    let now = twin.stencil.shows_twin();
    for in_table in [&colour, &depth] {
        let object = ShownObject::test_reads(Arc::clone(in_table), made.clone(), Some(stencil()));
        let side = side_of(&object, &view, None).expect("a side");
        assert_eq!(side.shows_twin, Arc::ptr_eq(in_table, &colour), "the stencil is in the twin now: {now}");
        assert!(Arc::ptr_eq(side.shown().unwrap(), in_table));
        assert!(side.twin.is_some() && Arc::ptr_eq(side.copy.as_ref().unwrap(), &depth));
        assert!(Marks::of_image(&ShownImage::Object(object), &view).has(Marks::TWIN));
    }
}

/// The texture at the address of a placed view, by name alone: the one whose image the slot has, also once it has ended or another came there.
#[test]
fn a_placed_view_is_used_as_one_of_the_texture_whose_image_the_slot_has() {
    const AT: u64 = 0x5_7e70_0000;
    let mut resource = [0; 14];
    (resource[0], resource[4], resource[6], resource[7], resource[8], resource[9], resource[12]) = (3, 64, 64, 1 << 16 | 1, 42, 1, 4);
    let mut desc = [0; 16];
    (desc[0], desc[1], desc[10], desc[11]) = (42, 4, AT as u32, (AT >> 32) as u32);
    let view = View::Placed(true, resource, desc);
    let named = |used: ImageUse| match used {
        ImageUse { shown: View::Unordered(name, 0, Some(words)), guard: None, source: None } if words[..] == desc[..10] => name,
        used => panic!("{:?}, held {}, from {:?}", used.shown, used.guard.is_some(), used.source.map(|source| source.0)),
    };
    let [old, new] = [0x7e74, 0x7e75].map(|n| (image(n), None));
    let first = crate::resource::test_texture_at(AT, &resource);
    crate::resource::test_show(first, old.clone());
    assert_eq!(named(ImageUse::of(&view, &old)), first as usize);
    assert_ne!(named(ImageUse::of(&view, &new)), first as usize, "another's image");
    crate::resource::test_release(first);
    let second = crate::resource::test_texture_at(AT, &resource);
    crate::resource::test_show(second, new.clone());
    assert_eq!(named(ImageUse::of(&view, &new)), second as usize);
    assert_eq!(named(ImageUse::of(&view, &old)), Arc::as_ptr(&old.0) as usize);
    crate::resource::test_release(second);
}

#[test]
fn an_image_is_marked_for_what_a_view_of_it_can_do() {
    let made = (image(0x7e72), None);
    let shown = |words| ShownImage::Object(ShownObject::test_reads(Arc::clone(&made.0), made.clone(), words));
    assert_eq!(Marks::of_image(&shown(None), &View::Shader(0, None)), Marks::NONE, "nearly every entry");
    assert_eq!(Marks::of_image(&shown(Some(stencil())), &View::Shader(0, Some(stencil()))), Marks::NONE, "a stencil without a twin stays where it is");
    assert!(Marks::of_image(&shown(None), &View::Unordered(0, 0, None)).has(Marks::STORED));
}
