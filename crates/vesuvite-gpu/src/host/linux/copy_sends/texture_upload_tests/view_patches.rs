//! Records of the view heap in the side list: behind the objects' fills, ahead of the title's lists, and again after a refusal.

use vesuvite_gpu_abi::graphics_heap::{CARD, HELD};

use super::*;
use crate::descriptor::cardrec::{before_lists, collect};
use crate::descriptor::cardrec::test_rig::stops::{Stop, hold_at};
use crate::descriptor::test_gate::TestGate;
use crate::resource::{test_show, test_texture_at};
use crate::host::linux::ring::InFlightSubmit;
use crate::host::linux::view_records::view_records_tests::{null_view, title_view_heap};
use crate::texevents::ObjectUpload;

const FRONT: BufferId = BufferId::from_parts(0x9c01, 1);
const HEAP: BufferId = BufferId::from_parts(0x9c02, 1);

fn with_heap(sim: Sim) -> u64 {
    card_heap(sim);
    title_view_heap(1024)
}

fn card_heap(sim: Sim) {
    let heap = GraphicsHeap { memory: HeapId::from_parts(0x9c03, 1), buffer: HEAP, card: CARD.at, held: true, front: Some(FRONT), cpu: None };
    assert!(sim.heap.set(heap).is_ok());
}

fn object_fill() -> (ObjectUpload, ImageId) {
    let image = ImageId::from_parts(0x9c04, 1);
    let shape = ImageShape { mips: 1, layers: 1, guest_planes: 1, host_aspects: HostAspects::Color, split_ds_layouts: false };
    let footprint = SubresourceFootprint { width: 64, height: 64, depth: 1, row_pitch: 256, ..Default::default() };
    let fill = ObjectUpload {
        host: crate::resource::HostTexture::test_with_shape(image, shape, BarrierLayout::UNDEFINED.0),
        placed: None,
        buffer: crate::host::OwnedBuffer::new(BufferId::from_parts(0x9c05, 1)),
        copies: vec![(0, PlacedSubresourceFootprint { offset: 0, footprint })],
        retile: None,
    };
    (fill, image)
}

/// One submission's side list ahead of `title`, sent if it was recorded; the calls made.
fn submission(sim: Sim, host: &Host, number: u64, fills: Vec<ObjectUpload>, title: CmdListHandle) -> Vec<Call> {
    sim.take_calls();
    let mut patches = collect(number);
    before_lists(&mut patches);
    let mut txn = crate::resource::LayoutTxn::new(crate::resource::LayoutTxn::next_id());
    let side = host.record_side_list(number, fills, Vec::new(), None, patches, &mut txn, 0);
    txn.finish();
    if let Ok(mut side) = side {
        let lists: Vec<_> = side.cmd.into_iter().chain([title]).collect();
        let value = host.submit(QueueKind::Graphics, &lists).expect("sent");
        host.flush_submit_worker();
        if side.cmd.is_some() {
            host.commit_side_send(&mut side, &mut InFlightSubmit::default(), value, None);
        }
    }
    sim.take_calls()
}

/// Copies into the view heap's copy by place, with the bytes they read; the last write of each place.
fn sent(sim: Sim, calls: &[Call]) -> HashMap<u32, [u32; 8]> {
    let mut out = HashMap::new();
    for call in calls {
        let Call::CopyBuffer { dst: FRONT, src, regions, .. } = call else { continue };
        let from = sim.buffers.lock().unwrap()[src].1;
        for region in regions {
            for n in 0..region.size / 32 {
                // SAFETY: the mock's upload memory is never freed.
                let record = unsafe { ((from as u64 + region.src_offset + 32 * n) as *const [u32; 8]).read() };
                out.insert(((region.dst_offset / 32) + n) as u32, record);
            }
        }
    }
    out
}

fn record(place: u64) -> [u32; 8] {
    // SAFETY: title memory of `title_view_heap`.
    unsafe { ((HELD.at + 32 * place) as *const [u32; 8]).read_volatile() }
}

alone!(a_sides_list_copies_images_then_records_then_waits_for_every_shader, |sim, host| {
    let start = with_heap(sim);
    crate::descriptor::write_mip_view(start + 32 * 5, null_view(1));
    let (fill, image) = object_fill();
    let title = CmdListHandle::from_parts(0x9c06, 1);
    let calls = submission(sim, host, 1, vec![fill], title);

    let at = |found: &dyn Fn(&Call) -> bool| calls.iter().position(found).unwrap_or_else(|| panic!("in {calls:#?}"));
    let image_copy = at(&|call| matches!(call, Call::Copy { dst: TextureCopyLocation::SubresourceIndex { image: to, .. }, .. } if *to == image));
    let first = at(&|call| matches!(call, Call::CopyBuffer { .. }));
    let last = calls.iter().rposition(|call| matches!(call, Call::CopyBuffer { .. })).unwrap();
    let barrier = |calls: &[Call], sync: [BarrierSync; 2], access: [BarrierAccess; 2]| {
        calls.iter().any(|call| matches!(call, Call::Barrier { globals, .. } if globals.iter().any(|g| g.sync == sync.map(|s| s.0) && g.access == access.map(|a| a.0))))
    };
    assert!(image_copy < first);
    // `COMMON` at `ALL` is every access of every stage, shader reads by address among them, and all that the backend put ahead of the list.
    assert!(barrier(&calls[image_copy..first], [BarrierSync::ALL, BarrierSync::COPY], [BarrierAccess::COMMON, BarrierAccess::COPY_DEST]));
    assert!(barrier(&calls[first..last], [BarrierSync::COPY; 2], [BarrierAccess::COPY_DEST; 2]), "the marked records come behind the first fill");
    assert!(barrier(&calls[last..], [BarrierSync::COPY, BarrierSync::ALL], [BarrierAccess::COPY_DEST, BarrierAccess::COMMON]));
    let Some(Call::Submit(QueueKind::Graphics, lists)) = calls.last() else { panic!("sent last: {calls:#?}") };
    assert_eq!(lists, &[opened(&calls), title]);
    let sent = sent(sim, &calls);
    assert_eq!((sent.len() as u64, sent[&5], sent[&6]), (HELD.len / 32, record(5), view_record::null(0)));
});

alone!(records_of_a_refused_side_list_go_with_the_next, |sim, host| {
    let start = with_heap(sim);
    let title = CmdListHandle::from_parts(0x9c06, 1);
    submission(sim, host, 1, Vec::new(), title);
    let write = |place: u64, n: u32| crate::descriptor::write_mip_view(start + 32 * place, null_view(n));
    for (n, refusal) in [&sim.refuse_helpers, &sim.fail_close, &sim.poisoned].into_iter().enumerate() {
        let n = n as u32;
        (write(5, 10 + n), write(9, 20 + n));
        let freed = record(9);
        refusal.store(true, Ordering::Relaxed);
        let calls = submission(sim, host, 2, Vec::new(), title);
        refusal.store(false, Ordering::Relaxed);
        assert!(!calls.iter().any(|call| matches!(call, Call::Submit(..))));
        crate::descriptor::cardrec::write::freed(start + 32 * 9);
        let calls = submission(sim, host, 3, Vec::new(), title);
        let sent = sent(sim, &calls);
        assert_eq!((sent[&5], sent[&9]), (record(5), freed), "a freed place still shows what lists may name");
        crate::descriptor::cardrec::write::given_back(start + 32 * 9);
    }
    let calls = submission(sim, host, 4, Vec::new(), title);
    assert_eq!(sent(sim, &calls), HashMap::from([(9, view_record::null(0))]));
    let calls = submission(sim, host, 5, Vec::new(), title);
    assert_eq!(calls, [Call::Submit(QueueKind::Graphics, vec![title])], "nothing changed: no side list");
});

fn slot(record: &[u32; 8]) -> u32 {
    record[4]
}

/// Whether the texture copies of `calls` into `image` were submitted, and where in them.
fn filled(calls: &[Call], image: ImageId) -> Option<usize> {
    calls.iter().position(|call| matches!(call, Call::Copy { dst: TextureCopyLocation::SubresourceIndex { image: to, .. }, .. } if *to == image))
}

/// A whole submission through `Host::execute`: the calls made.
fn executed(sim: Sim, host: &Host, list: u32) -> Vec<Call> {
    let title = crate::host::HostList::new(CmdListHandle::from_parts(list, 1));
    executes(sim, host, &title)
}

fn executes(sim: Sim, host: &Host, title: &crate::host::HostList) -> Vec<Call> {
    let _ = title.recording().cmd();
    sim.finishes.store(true, Ordering::Relaxed);
    sim.take_calls();
    host.execute(&[title]);
    host.flush_submit_worker();
    sim.take_calls()
}

alone!(a_texture_uploaded_by_a_submission_is_in_its_view_heap_an_object_at_its_handle_too, |sim, host| {
    let start = with_heap(sim);
    executed(sim, host, 0x9d00);
    let handle = crate::mips::hand_out_loaded(&crate::mips::Loaded {
        texture: 0x2000,
        desc: SMALL.resource(),
        memory: SMALL.title_memory(),
        size: SMALL.title_bytes() as u64,
        row_prefix_len: 0,
    });
    let object = test_texture_at(handle, &SMALL.resource());
    let View::Placed(_, _, desc) = SMALL.view(handle, 0) else { unreachable!() };
    crate::descriptor::write_mip_view(start + 32 * 5, SMALL.view(handle, 0));
    assert!(crate::descriptor::test_write(start + 32 * 6, View::Shader(object as usize, desc.first_chunk().copied())));
    assert_eq!((slot(&record(5)), slot(&record(6))), (0, 0), "its copy is not queued");
    let calls = executed(sim, host, 0x9d01);
    let sent = sent(sim, &calls);
    for place in [5, 6] {
        assert_ne!(slot(&record(place)), 0);
        assert_eq!(sent.get(&(place as u32)), Some(&record(place)), "place {place}: point 2 comes behind the drain");
    }
    let image = shown(SMALL, handle, 0).1;
    let records = calls.iter().position(|call| matches!(call, Call::CopyBuffer { dst: FRONT, .. })).expect("records");
    assert!(filled(&calls, image).expect("its levels") < records);
});

// Light written as R32_UINT and read as R9G9B9E5, by a shader that picks the view by index: no table names it.
alone!(a_placed_view_that_reads_the_titles_texture_in_another_format_has_its_image_before_the_first_list_behind_its_write, |sim, host| {
    use super::answers::{flat, placed, srv};
    sim.objects.store(true, Ordering::Relaxed);
    let start = with_heap(sim);
    executed(sim, host, 0x9d00);
    let light = test_texture_at(0x5_F100_0000, &flat(42, 4));
    let View::Placed(_, resource, desc) = placed(false, 0x5_F100_0000, flat(67, 0), srv(67)) else { unreachable!() };
    crate::descriptor::create_placed_srv(std::ptr::null(), &resource, &desc, start + 32 * 5);
    assert_eq!(slot(&record(5)), 0);
    let calls = executed(sim, host, 0x9d01);
    let at = |found: &dyn Fn(&Call) -> bool| calls.iter().position(found).unwrap_or_else(|| panic!("in {calls:#?}"));
    let title = CmdListHandle::from_parts(0x9d01, 1);
    let records = at(&|call| matches!(call, Call::CopyBuffer { dst: FRONT, .. }));
    assert!(records < at(&|call| matches!(call, Call::Submit(_, lists) if lists.contains(&title))));
    assert_ne!(slot(&record(5)), 0);
    assert_eq!(sent(sim, &calls).get(&5), Some(&record(5)));
    let shown = crate::descriptor::cardrec::at_bind::shown_in(slot(&record(5))).expect("an image").0.id();
    assert_eq!(shown, crate::descriptor::cardrec::now::ShownId::Image(crate::resource::host_side(light).expect("made").0.image));
});

// A batch that picks was prepared and waits; another one goes first.
alone!(views_with_no_image_are_counted_by_the_lists_that_are_sent_and_no_others, |sim, host| {
    let start = with_heap(sim);
    let counted = || crate::descriptor::cardrec::report::NULL_FOR_PICKS.get();
    let list = |id: u32, picks: bool| {
        let list = crate::host::HostList::new(CmdListHandle::from_parts(id, 1));
        list.note_reads_records();
        if picks {
            list.note_picks_records();
        }
        list
    };
    let (picks, other) = (list(0x9d10, true), list(0x9d11, false));
    let mut desc = [0u32; 14];
    (desc[0], desc[4], desc[6], desc[7], desc[8], desc[9], desc[12]) = (3, 64, 64, 1 << 16 | 1, 28, 1, 4);
    let object = test_texture_at(0x5_F200_0000, &desc);
    crate::descriptor::create_srv(std::ptr::null(), object, std::ptr::null(), start + 32 * 5);
    crate::descriptor::before_submission(|| vec![&picks]);
    executes(sim, host, &other);
    assert_eq!(counted(), 0, "none of the lists sent picks");
    executes(sim, host, &picks);
    assert_eq!(counted(), 1);
});

// An object gets its image, and its fill is queued, as the submission is about to look at the records.
alone!(a_record_never_goes_ahead_of_its_objects_fill, |sim, host| {
    let start = with_heap(sim);
    executed(sim, host, 0x9d00);
    let mut desc = [0u32; 14];
    (desc[0], desc[4], desc[6], desc[7], desc[8], desc[9]) = (3, 64, 64, 1 << 16 | 1, 28, 1);
    let object = test_texture_at(0x5_F000_0000, &desc) as usize;
    assert!(crate::descriptor::test_write(start + 32 * 5, View::Shader(object, None)));
    let (fill, image) = object_fill();
    sim.images.lock().unwrap().insert(image, crate::resource::placed_host_desc(&desc).expect("a texture"));
    let gate = TestGate::new();
    let calls = std::thread::scope(|scope| {
        let submitting = scope.spawn(|| {
            hold_at(Stop::Collect, None, &gate);
            executed(sim, host, 0x9d01)
        });
        gate.wait_paused();
        // As its making does: the fill first, then the image.
        let host_copy = fill.host.clone();
        crate::texevents::requeue_objects(vec![fill]);
        test_show(object as crate::object::This, (host_copy, None));
        gate.resume();
        submitting.join().unwrap()
    });
    let sent = sent(sim, &calls);
    assert_ne!(slot(sent.get(&5).expect("point 1 finds it")), 0);
    let records = calls.iter().position(|call| matches!(call, Call::CopyBuffer { dst: FRONT, .. })).expect("records");
    let fill = filled(&calls, image).unwrap_or_else(|| panic!("point 1 comes ahead of the take of the objects' uploads: {calls:?}"));
    assert!(fill < records);
});

/// Has the graphics heap fed and a buffer object used, as a list that names both does: their first bytes wait for a submission. The buffer of the object's copy.
fn title_bytes() -> BufferId {
    use vesuvite_gpu_abi::graphics_heap::FED;
    const OBJECT: u64 = 0x1_9000_0000;
    for (at, len) in [(FED.at, FED.len), (OBJECT, 0x8000)] {
        crate::test_pages::map(at, len as usize, crate::test_pages::Access::Write);
        crate::titleviews::title_memory_view(at as usize, len as usize, 1, 0);
    }
    crate::heapfeed::hooked();
    crate::regions::reserved(FED.at as usize, FED.len as usize, 0x2040_6000, 0x27, 0x8404, true);
    crate::shadow::register(0x5401, FED.at, FED.len);
    assert_eq!(crate::shadow::find(FED.at + 0x100, 256).expect("a list uses the heap").buffer, HEAP);
    crate::shadow::register_object(crate::bufobj::Object::new(OBJECT as usize, 0x1000, 0, 0, crate::bufobj::Heap::Coherent, true, false));
    let copy = crate::shadow::find(OBJECT, 16).expect("a list uses the object").buffer;
    assert!(crate::heapfeed::queued_for_test() && crate::shadow::owned_sends_waiting());
    copy
}

alone!(a_submission_whose_records_find_no_upload_memory_is_refused_with_its_lists_and_the_next_one_has_them, |sim, host| {
    let start = with_heap(sim);
    let refused = || vesuvite_core::faults::snapshot_nonzero().iter().filter(|f| f.name == "patch_no_memory").map(|f| f.count).sum::<u64>();
    crate::descriptor::write_mip_view(start + 32 * 5, null_view(1));
    let submitted = |calls: &[Call], list: u32| calls.iter().any(|call| matches!(call, Call::Submit(_, lists) if lists.contains(&CmdListHandle::from_parts(list, 1))));
    let (fill, image) = object_fill();
    crate::texevents::requeue_objects(vec![fill]);
    // The title's own bytes: the graphics heap's first fill, and the first upload of a buffer object's copy.
    let buffer = title_bytes();
    let live = crate::reclaim::HOST.report().live;
    let taken = |calls: &[Call], buffer: BufferId| calls.iter().filter(|call| matches!(call, Call::CopyBuffer { dst, .. } if *dst == buffer)).count();
    sim.refuse_card_uploads.store(true, Ordering::Relaxed);
    for list in [0x9d00, 0x9d01] {
        let calls = executed(sim, host, list);
        assert!(!submitted(&calls, list) && filled(&calls, image).is_none(), "{calls:?}");
        assert!(sent(sim, &calls).is_empty() && taken(&calls, HEAP) == 0 && taken(&calls, buffer) == 0);
    }
    assert_eq!(refused(), 2);
    assert_eq!(crate::host::linux::copy_queue::uploads_dropped(), 0, "nothing of the title's was taken");
    assert_eq!(crate::reclaim::HOST.report().live, live, "the lists that never went hold nothing back");
    sim.refuse_card_uploads.store(false, Ordering::Relaxed);
    let calls = executed(sim, host, 0x9d02);
    assert!(submitted(&calls, 0x9d02));
    assert_eq!(sent(sim, &calls).get(&5), Some(&record(5)));
    assert!(filled(&calls, image).is_some(), "the object's upload went back into its queue");
    assert!(taken(&calls, HEAP) > 0 && taken(&calls, buffer) > 0, "the title's bytes: {calls:?}");
    let calls = executed(sim, host, 0x9d03);
    assert!(submitted(&calls, 0x9d03) && sent(sim, &calls).is_empty());
    assert_eq!(refused(), 2);
});
