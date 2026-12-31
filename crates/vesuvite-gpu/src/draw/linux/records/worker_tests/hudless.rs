//! The title's own draw of its interface over the frame, and the copy ahead of it (`crate::hudless`).

use std::collections::HashMap;

use vesuvite_gpu_abi::{BarrierAccess, BarrierSync, ImageId, TextureBarrier};

use super::*;
use super::super::super::draw::micro_capture_tests::ImageOp;
use crate::host::HostList;
use crate::hudless::{Picture, Why, for_present};
use crate::hudless::tests::ON;
use crate::titlecopy::Frame;

struct Rig {
    b: Bench,
    scene: Pipe,
    interface: Pipe,
    at: u64,
}

impl Rig {
    fn new() -> Self {
        let [_, vertex, _, pixel] = programs();
        let mut b = with_workers();
        *b.backend.described.lock().unwrap() = Some(HashMap::new());
        let [scene, interface] = [4, 1].map(|samples| Pipe::graphics([&vertex, &pixel], false, samples));
        // The programs here are not the title's: which pair it is, `crate::hudless::tests` asks.
        interface.host.of_binds.interface.set(true).expect("no draw of it before");
        let at = b.table(&[vesuvite_gpu_abi::view_record::null(0)]);
        Self { b, scene, interface, at }
    }

    fn target(&self) -> (u64, ImageId) {
        graphics::target(graphics::texture(graphics::RGBA8, graphics::COLOR_TARGET), false)
    }

    fn list(&self) -> HostList {
        HostList::new(crate::backend::backend().expect("installed").create_cmd_list(vesuvite_gpu_abi::QueueKind::Graphics, true).unwrap())
    }

    /// `pipes` drawn one behind the other into `target`, in one pass; the images made and the calls that concern images.
    fn draws(&self, list: &HostList, target: u64, pipes: &[&Pipe], vertices: u32) -> (usize, Vec<ImageOp>) {
        self.draws_with(list, (&[target], None), self.at, pipes, vertices)
    }

    /// [`Self::draws`] into color targets and with a depth picture, with the table at `table`.
    fn draws_with(&self, list: &HostList, (colors, depth): (&[u64], Option<u64>), table: u64, pipes: &[&Pipe], vertices: u32) -> (usize, Vec<ImageOp>) {
        let images = || self.b.backend.described.lock().unwrap().as_ref().expect("set").len();
        let before = images();
        let mut state = State::default();
        state.set_heaps(&[heap_of(&self.b)]);
        state.set_targets(list, &colors.iter().map(|&color| TargetRef::rtv(color)).collect::<Vec<_>>(), depth.map(TargetRef::dsv).unwrap_or_default());
        state.set_topology(list, 4);
        self.b.backend.image_ops.lock().unwrap().clear();
        for pipe in pipes {
            state.set_pipeline(pipe.title);
            state.set_table(false, 0, table, bound(table, list.live_serial()));
            state.draw(list, vertices, 1, 0, 0);
        }
        (images() - before, std::mem::take(&mut *self.b.backend.image_ops.lock().unwrap()))
    }

    /// A list that laid the interface over `target`, and the picture it copied into.
    fn lays(&self, target: (u64, ImageId)) -> (HostList, Option<ImageId>) {
        let list = self.list();
        let ops = self.draws(&list, target.0, &[&self.interface], 3).1;
        let copy = ops.iter().find_map(|op| if let ImageOp::Copy { dst, src } = *op { Some((dst, src)) } else { None });
        assert!(copy.is_none_or(|(_, src)| src == target.1));
        (list, copy.map(|(dst, _)| dst))
    }
}

/// The title presents `target`, and frame generation asks.
fn presents(target: (u64, ImageId)) -> Result<Arc<Picture>, Why> {
    crate::queue::present_for_test();
    for_present(target.1, Frame::for_test(crate::queue::presented()))
}

/// The title submits `lists` in the frame its next present shows, and the host gives them to the card.
fn submits(host: &crate::host::Host, lists: &[&HostList]) {
    lists.iter().for_each(|list| list.hudless.given(Frame::for_test(crate::queue::presented() + 1)));
    host.execute(lists);
}

fn shown(target: (u64, ImageId)) -> Result<ImageId, Why> {
    presents(target).map(|p| p.image)
}

/// Whether `op` puts all that writes `target` ahead of it before a copy's read, and the target's next use behind that.
fn orders(op: &ImageOp, target: ImageId, copy_behind: bool) -> bool {
    let ImageOp::Barrier(globals, textures) = op else { return false };
    let (drawn, read) = ((BarrierSync::RENDER_TARGET.0, BarrierAccess::RENDER_TARGET.0), (BarrierSync::COPY.0, BarrierAccess::COPY_SOURCE.0));
    let (from, to) = if copy_behind { (drawn, read) } else { (read, drawn) };
    let turns = |t: &TextureBarrier| t.image == target && (t.sync, t.access) == ([from.0, to.0], [from.1, to.1]) && t.sub[0] == u32::MAX && !t.discard;
    // The pass that ends stores all its targets, and the next one loads them.
    let all = (BarrierSync::RENDER_TARGET.0 | BarrierSync::DEPTH_STENCIL.0, BarrierAccess::RENDER_TARGET.0 | BarrierAccess::DEPTH_STENCIL_WRITE.0);
    let splits = globals.iter().any(|g| (0..2).all(|half| g.sync[half] & all.0 == all.0 && g.access[half] & all.1 == all.1));
    splits && textures.iter().any(turns)
}

#[test]
fn the_copy_stands_between_the_scene_and_the_interface_and_is_ordered_against_both() {
    if !alone(module_path!(), "the_copy_stands_between_the_scene_and_the_interface_and_is_ordered_against_both") {
        return;
    }
    let rig = Rig::new();
    ON.set(true);
    let target = rig.target();
    let list = rig.list();
    let (made, ops) = rig.draws(&list, target.0, &[&rig.scene, &rig.interface, &rig.scene], 3);
    assert_eq!(made, 1);
    let copy = ops.iter().position(|op| matches!(op, ImageOp::Copy { src, .. } if *src == target.1)).unwrap_or_else(|| panic!("a copy: {ops:?}"));
    let draws: Vec<usize> = (0..ops.len()).filter(|&i| ops[i] == ImageOp::Draw).collect();
    assert_eq!(draws.len(), 3);
    assert!(draws[0] < copy && copy < draws[1], "behind the scene, ahead of the interface: {ops:?}");
    assert!(ops[draws[0]..copy].iter().any(|op| orders(op, target.1, true)), "{ops:?}");
    assert!(ops[copy..draws[1]].iter().any(|op| orders(op, target.1, false)), "{ops:?}");
    assert_eq!(draws[2], draws[1] + 1, "nothing for a draw behind it");
    assert_eq!(list.fault(), None);
}

#[test]
fn without_frame_generation_the_interface_is_a_draw_like_any_other() {
    if !alone(module_path!(), "without_frame_generation_the_interface_is_a_draw_like_any_other") {
        return;
    }
    let rig = Rig::new();
    let target = rig.target();
    let off = rig.draws(&rig.list(), target.0, &[&rig.scene, &rig.interface, &rig.scene], 3);
    assert_eq!(off, (0, vec![ImageOp::Draw; 3]), "no picture, no call but the draws");
    assert_eq!(shown(target), Err(Why::Off));
    ON.set(true);
    let others = rig.draws(&rig.list(), target.0, &[&rig.scene; 3], 3);
    assert_eq!(others, off, "and with it no other draw is touched");
}

#[test]
fn a_present_is_given_what_the_lists_sent_ahead_of_it_copied() {
    if !alone(module_path!(), "a_present_is_given_what_the_lists_sent_ahead_of_it_copied") {
        return;
    }
    let rig = Rig::new();
    ON.set(true);
    let host = crate::host::host().expect("a host");
    let (target, other) = (rig.target(), rig.target());
    assert_eq!(shown(target), Err(Why::NeverDrawn));

    let (list, copy) = rig.lays(target);
    assert!(copy.is_some());
    assert_eq!(shown(target), Err(Why::NeverDrawn), "recorded and not sent");
    submits(host, &[&list]);
    assert_eq!(shown(target).ok(), copy);
    assert_eq!(shown(target), Err(Why::NoDraw), "the frame behind it has none");

    // Thrown away before it is sent, and recorded anew without the interface.
    let (thrown, _) = rig.lays(target);
    thrown.reset();
    rig.draws(&thrown, target.0, &[&rig.scene], 3);
    submits(host, &[&thrown]);
    assert_eq!(shown(target), Err(Why::NoDraw));

    let two = [rig.lays(target).0, rig.lays(target).0];
    submits(host, &[&two[0], &two[1]]);
    assert_eq!(shown(target), Err(Why::TwoDraws));

    let (list, _) = rig.lays(other);
    submits(host, &[&list]);
    assert_eq!(shown(target), Err(Why::OtherTexture));

    let list = rig.list();
    let ops = rig.draws(&list, target.0, &[&rig.interface], 6).1;
    submits(host, &[&list]);
    assert_eq!((ops, shown(target)), (vec![ImageOp::Draw], Err(Why::NotOneTriangle)));

    let list = rig.list();
    let queries = crate::query::test_occlusion_heap(8);
    crate::query::begin(&list, queries, crate::query::OCCLUSION, 0);
    let ops = rig.draws(&list, target.0, &[&rig.interface], 3).1;
    crate::query::end(&list, queries, crate::query::OCCLUSION, 0);
    submits(host, &[&list]);
    assert_eq!((ops, shown(target)), (vec![ImageOp::Draw], Err(Why::QueryOpen)), "a count of the title's is not split");
}

#[test]
fn a_picture_is_free_again_when_card_list_and_present_are_through_with_it() {
    if !alone(module_path!(), "a_picture_is_free_again_when_card_list_and_present_are_through_with_it") {
        return;
    }
    let rig = Rig::new();
    ON.set(true);
    let host = crate::host::host().expect("a host");
    let target = rig.target();

    // Kept by whoever presents them: four, then none.
    let mut kept = Vec::new();
    for _ in 0..4 {
        let (list, copy) = rig.lays(target);
        submits(host, &[&list]);
        drop(list);
        let given = presents(target).unwrap_or_else(|why| panic!("{why:?}"));
        assert_eq!(Some(given.image), copy);
        assert!(kept.iter().all(|k: &Arc<Picture>| k.image != given.image), "one each");
        kept.push(given);
    }
    host.reap_in_flight();
    let (list, copy) = rig.lays(target);
    assert_eq!(copy, None);
    submits(host, &[&list]);
    assert_eq!(shown(target), Err(Why::NoFreePicture));
    drop(list);
    let freed = kept.pop().expect("four").image;
    let (list, copy) = rig.lays(target);
    assert_eq!(copy, Some(freed), "the one let go");
    // Never sent: free at once.
    list.release();
    assert_eq!(rig.lays(target).1, Some(freed));

    // Another size: pictures of its own, and the old ones go when nobody has them.
    rig.b.backend.described.lock().unwrap().as_mut().expect("set").get_mut(&target.1).expect("described").width = 128;
    let (list, copy) = rig.lays(target);
    assert!(copy.is_some_and(|image| image != freed && kept.iter().all(|k| k.image != image)));
    submits(host, &[&list]);
    let wide = presents(target).unwrap_or_else(|why| panic!("{why:?}"));
    assert_eq!((wide.size, kept.len()), ([128, 64], 3));
    drop(list);
    host.reap_in_flight();

    // The three of the size before count for as long as somebody has them.
    let (list, copy) = rig.lays(target);
    assert_eq!(copy, None, "a fifth picture");
    submits(host, &[&list]);
    assert_eq!(shown(target), Err(Why::NoFreePicture));
    crate::hudless::forget();
    assert_eq!(rig.lays(target).1, None, "switching off and on again frees none that is still read");
    drop(kept);
    assert!(rig.lays(target).1.is_some_and(|image| image != wide.image));
}

#[test]
fn a_draw_whose_frame_cannot_be_told_is_left_as_it_is_and_says_why() {
    if !alone(module_path!(), "a_draw_whose_frame_cannot_be_told_is_left_as_it_is_and_says_why") {
        return;
    }
    let mut rig = Rig::new();
    ON.set(true);
    let [own, other] = [(); 2].map(|()| graphics::texture(graphics::RGBA8, graphics::COLOR_TARGET));
    let [target, second] = [own, other].map(|texture| graphics::target(texture, false));
    let depth = graphics::texture(graphics::D32, graphics::DEPTH_TARGET);
    let [reads_own, reads_other, reads_depth] = [own, other, depth].map(|texture| {
        let record = rig.b.record(&crate::descriptor::View::Shader(texture as usize, None));
        rig.b.table(&[record])
    });
    let depth = graphics::target(depth, true).0;
    let lays_with = |targets: (&[u64], Option<u64>), table: u64| {
        let list = rig.list();
        let ops = rig.draws_with(&list, targets, table, &[&rig.interface], 3).1;
        // The mock has no bytes of the title's views to run the list with.
        list.hudless.given(Frame::for_test(crate::queue::presented() + 1));
        crate::hudless::sent(&list.hudless);
        let why = shown(target).err();
        list.release();
        (ops.iter().any(|op| matches!(op, ImageOp::Copy { .. })), why)
    };
    let lays = |colors: &[u64], table: u64| lays_with((colors, None), table);
    assert_eq!(lays_with((&[target.0], Some(depth)), reads_depth), (false, Some(Why::ReadsTarget)));
    assert_eq!(lays_with((&[target.0], Some(depth)), reads_other), (true, None), "a depth picture is bound and not read");
    assert_eq!(lays(&[target.0], reads_depth), (true, None), "one is read and not bound");
    assert_eq!(lays(&[target.0], reads_other), (true, None), "another texture is read");
    assert_eq!(lays(&[target.0], reads_own), (false, Some(Why::ReadsTarget)));
    assert_eq!(lays(&[target.0, second.0], reads_other), (false, Some(Why::NotOneTarget)));

    type Changes = fn(&mut vesuvite_gpu_abi::ResourceDesc);
    let shapes: [(&str, Changes); 5] = [
        ("levels", |d| d.mip_levels = 2),
        ("layers", |d| d.depth_or_array_size = 2),
        ("samples", |d| d.sample_desc.count = 4),
        ("a volume", |d| d.dimension = 4),
        ("a format that is not shown", |d| d.format = vesuvite_gpu_abi::DxgiFormat(41)),
    ];
    let plain = *rig.b.backend.described.lock().unwrap().as_ref().expect("set").get(&target.1).expect("described");
    for (what, change) in shapes {
        let mut desc = plain;
        change(&mut desc);
        rig.b.backend.described.lock().unwrap().as_mut().expect("set").insert(target.1, desc);
        assert_eq!(lays(&[target.0], reads_other), (false, Some(Why::NotPlain)), "{what}");
    }
}

#[test]
fn a_picture_the_card_still_writes_is_not_given_out_again() {
    if !alone(module_path!(), "a_picture_the_card_still_writes_is_not_given_out_again") {
        return;
    }
    let rig = Rig::new();
    ON.set(true);
    let host = crate::host::host().expect("a host");
    let target = rig.target();
    let through = Arc::new(AtomicBool::new(false));
    let gate = through.clone();
    *rig.b.backend.lands_at_a_wait.lock().unwrap() = Some(Arc::new(move || {
        within_looks(|| gate.load(Acquire).then_some(())).expect("the test lets the card go on");
    }));
    let (list, first) = rig.lays(target);
    submits(host, &[&list]);
    // The list is given back and the present is through; the card is not.
    list.release();
    assert_eq!(shown(target).ok(), first);
    let (unsent, second) = rig.lays(target);
    assert!(second.is_some() && second != first, "{first:?} is the card's still");
    through.store(true, Release);
    within_looks(|| {
        host.reap_in_flight();
        let (list, now) = rig.lays(target);
        list.release();
        (now == first).then_some(())
    })
    .expect("free when the card is through");
    unsent.release();
}
