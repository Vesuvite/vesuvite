//! `cardrec::now` on real images, twins and drains: it answers with the image the title's view names and the view of it, and makes nothing itself.

use super::lost_slots::send_with;
use super::*;
use crate::descriptor::cardrec::now::{Key, Look, Now, ShownId, ShownImage, Why, named_cell, now};
use crate::resource::{host_side, test_release, test_texture_at, test_tried};

const TARGET: u32 = 1;
const DEPTH: u32 = 2;
const UNORDERED: u32 = 4;

pub(super) fn flat(format: u32, flags: u32) -> [u32; 14] {
    let mut words = [0; 14];
    (words[0], words[4], words[6], words[7], words[8], words[9], words[12]) = (3, 64, 64, 1 << 16 | 1, format, 1, flags);
    words
}

pub(super) fn srv(format: u32) -> [u32; 10] {
    [format, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0]
}

pub(super) fn uav(format: u32) -> [u32; 10] {
    [format, 4, 0, 0, 0, 0, 0, 0, 0, 0]
}

pub(super) fn placed(unordered: bool, address: u64, resource: [u32; 14], words: [u32; 10]) -> View {
    let mut desc = [0; 16];
    desc[..10].copy_from_slice(&words);
    (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
    View::Placed(unordered, resource, desc)
}

fn answer(view: &View) -> (Now, Vec<Key>) {
    let (cell, mut keys) = (named_cell(view), Vec::new());
    let mut list = |key| keys.push(key);
    let now = now(view, cell.as_ref(), &mut Look::new(&mut list));
    (now, keys)
}

#[track_caller]
fn shows(view: &View) -> ShownImage {
    match answer(view).0 {
        Now::Show(shown) => shown,
        other => panic!("{view:?}: {}", name(&other)),
    }
}

fn name(now: &Now) -> String {
    match now {
        Now::Show(shown) => format!("shows {:?}", shown.id()),
        Now::Keep(_) => "keep".into(),
        Now::NotMade => "not made".into(),
        Now::Gone(why) => format!("gone: {why:?}"),
    }
}

struct Bench {
    sim: Sim,
    next: std::cell::Cell<u32>,
}

impl Bench {
    fn new(sim: Sim) -> Self {
        sim.objects.store(true, Ordering::Relaxed);
        Self { sim, next: std::cell::Cell::new(0) }
    }

    fn images(&self) -> usize {
        self.sim.images.lock().unwrap().len()
    }

    /// The image the final set gets for `view` as it stands, which it shows in the format and from the level the view names.
    #[track_caller]
    fn answered(&self, view: &View) -> ImageId {
        let slot = self.next.replace(self.next.get() + 1);
        let shown = shows(view);
        assert!(shown.test_write(DescHeapHandle(std::num::NonZeroU64::new(0xF1A1).unwrap()), slot), "{view:?}");
        let (image, desc) = self.sim.views.lock().unwrap()[&slot].clone();
        assert_eq!(shown.id(), ShownId::Image(image));
        let (words, writes) = match view {
            View::Shader(_, words) => (*words, false),
            View::Unordered(_, _, words) => (*words, true),
            View::Placed(writes, _, desc) => (desc.first_chunk().copied(), *writes),
            _ => panic!("{view:?} is of no image"),
        };
        if let Some(words) = words {
            let level = if writes { format!("mip_slice: {}", words[2]) } else { format!("most_detailed_mip: {}", words[4]) };
            assert!(desc.contains(&format!("format: DxgiFormat({})", words[0])) && desc.contains(&level), "{view:?} is shown as {desc}");
        }
        image
    }

    /// Asked before anything is made, then after a fill had its image made.
    #[track_caller]
    fn answered_once_made(&self, view: &View) -> ImageId {
        let images = self.images();
        let (first, keys) = answer(view);
        assert!(matches!(first, Now::NotMade), "{view:?}: {}", name(&first));
        assert_eq!(self.images(), images, "{view:?}: the question makes no image");
        assert!(!keys.is_empty());
        drop(crate::descriptor::host::texture_use(view));
        self.answered(view)
    }
}

/// The image of the title's texture `texture`, which is made.
fn image_of(texture: crate::object::This) -> ImageId {
    assert!(test_tried(texture));
    host_side(texture).expect("made").0.image
}

/// The image of the texture of `desc` at `at`.
fn image_at(at: u64, desc: &[u32; 14]) -> ImageId {
    image_of(crate::resource::texture_at(at, desc).expect("a texture").this())
}

alone!(every_kind_of_object_view_is_answered_with_its_image_once_that_is_made, |sim, host| {
    let _ = host;
    let bench = Bench::new(sim);
    let colour = test_texture_at(0x5_6000_0000, &flat(28, TARGET | UNORDERED));
    let image = bench.answered_once_made(&View::Shader(colour as usize, Some(srv(28))));
    assert_eq!(image, image_of(colour));
    for view in [
        View::Shader(colour as usize, None),
        View::Unordered(colour as usize, 0, Some(uav(28))),
        View::Unordered(colour as usize, 0, None),
        placed(true, 0x5_6000_0000, flat(28, UNORDERED), uav(28)),
    ] {
        assert_eq!(bench.answered(&view), image, "{view:?}");
    }

    let placed_target = test_texture_at(0x5_6100_0000, &flat(28, UNORDERED));
    let shown = bench.answered_once_made(&placed(true, 0x5_6100_0000, flat(28, UNORDERED), uav(28)));
    assert_eq!(shown, image_of(placed_target));
    let shown = bench.answered_once_made(&placed(true, 0x5_6200_0000, flat(28, UNORDERED), uav(28)));
    assert_eq!(shown, image_at(0x5_6200_0000, &flat(28, UNORDERED)));

    // Light written as R32_UINT and read as R9G9B9E5: a view of the written texture where its image can be seen so.
    let light = test_texture_at(0x5_6300_0000, &flat(42, UNORDERED));
    let read = placed(false, 0x5_6300_0000, flat(67, 0), srv(67));
    assert_eq!(bench.answered_once_made(&read), image_of(light));
    sim.objects.store(false, Ordering::Relaxed);
    let at = 0x5_6400_0000;
    let without = test_texture_at(at, &flat(42, UNORDERED));
    let refused = View::Unordered(without as usize, 0, Some(uav(42)));
    assert!(matches!(answer(&refused).0, Now::NotMade));
    assert!(host_side(without).is_none(), "the host makes no image");
    assert!(matches!(answer(&refused).0, Now::Gone(Why::Refused)));
    sim.objects.store(true, Ordering::Relaxed);
    // Its image was refused, so the light is read from a texture of the view's own, not made yet.
    let own = placed(false, at, flat(67, 0), srv(67));
    assert_eq!(bench.answered_once_made(&own), image_at(at, &flat(67, 0)));
    // Another shape: a texture of its own as well.
    let half = { let mut d = flat(67, 0); d[6] = 32; placed(false, 0x5_6300_0000, d, srv(67)) };
    assert_ne!(bench.answered_once_made(&half), image_of(light));

    // A texture the title fills, and a placed view of it: two images, both fed.
    let memory = {
        let bytes = Box::leak(vec![0u8; 1 << 18].into_boxed_slice());
        (bytes.as_ptr() as u64).next_multiple_of(1 << 16)
    };
    let filled = test_texture_at(memory, &flat(28, 0));
    let object = bench.answered_once_made(&View::Shader(filled as usize, Some(srv(28))));
    assert_eq!(object, image_of(filled));
    assert_ne!(bench.answered_once_made(&placed(false, memory, flat(28, 0), srv(28))), object);
});

alone!(a_writable_view_of_a_depth_texture_is_answered_with_its_twin_and_marks_nothing, |sim, host| {
    let _ = host;
    sim.objects.store(true, Ordering::Relaxed);
    // The console's 24-bit depth with stencil, written as depth (the plane's twin) and as stencil; and depth alone.
    let cases = [(0x5_7000_0000, 45, uav(46), true), (0x5_7100_0000, 45, uav(47), false), (0x5_7200_0000, 40, uav(41), false)];
    for (at, format, words, plane) in cases {
        let resource = flat(format, DEPTH | UNORDERED);
        let texture = test_texture_at(at, &resource);
        let views = [View::Unordered(texture as usize, 0, Some(words)), placed(true, at, resource, words)];
        for view in &views {
            assert!(matches!(answer(view).0, Now::NotMade), "{view:?}");
        }
        let (copy, twin) = host_side(texture).expect("made");
        let twin = twin.expect("a twin");
        let written = if plane { twin.plane.as_ref().expect("a plane's twin").image } else { twin.colour.image };
        assert_ne!(written, copy.image, "shaders write a twin");
        for view in &views {
            assert_eq!(shows(view).id(), ShownId::Image(written), "{view:?}");
        }
        assert_eq!((twin.test_asked(), twin.stencil.viewed()), ([false; 2], false), "a question marks nothing: the slot that shows it does");
    }
});

alone!(a_view_waits_for_the_copy_into_its_image_to_be_queued, |sim, host| {
    let bench = Bench::new(sim);
    let loaded = |texture| {
        crate::mips::hand_out_loaded(&crate::mips::Loaded {
            texture,
            desc: SMALL.resource(),
            memory: SMALL.title_memory(),
            size: SMALL.title_bytes() as u64,
            row_prefix_len: 0,
        })
    };
    let handle = loaded(0x2000);
    let object = test_texture_at(handle, &SMALL.resource());
    let View::Placed(_, _, desc) = SMALL.view(handle, 0) else { unreachable!() };
    let views = [SMALL.view(handle, 0), SMALL.view(handle, 1), View::Shader(object as usize, desc.first_chunk().copied())];
    let mut uploads = Vec::new();
    for view in &views {
        let (now, keys) = answer(view);
        assert!(matches!(now, Now::Keep(_)), "{view:?}: {}", name(&now));
        uploads.push(*keys.iter().find(|k| matches!(k, Key::Upload(_))).expect("it waits for the upload"));
    }
    assert!(uploads.iter().all(|key| *key == uploads[0]), "one upload serves the handle's views and its object's");

    send_with(host, || ());
    for view in &views {
        assert_eq!(bench.answered(view), shown(SMALL, handle, 0).1, "{view:?}");
    }

    test_release(object);
    let unread = SMALL.view(crate::mips::HANDLE | 0x0001_0000_0777, 0);
    let (now, keys) = answer(&unread);
    assert!(matches!(now, Now::Gone(Why::NoTexture(crate::texevents::Miss::Creation))), "{}", name(&now));
    assert!(keys.iter().all(|k| matches!(k, Key::At(_))));
});
