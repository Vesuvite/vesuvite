//! What a recording of draws on records could not keep, each by its own name.

use vesuvite_shader::FssmDynamicHeapAccess;

use super::*;
use crate::draw::linux::records::capture_parts::stage_resource_heap_filter;

/// The place of the view heap where `record` lies, whoever wrote it.
fn place_of(b: &mut Bench, record: Words) -> u32 {
    let at = b.table(&[record]);
    let (heap, handle) = (b.state.view_heap().expect("the bench's"), at);
    heap.index(handle).expect("in the heap")
}

fn title_says_it_picks(p: &HostPipeline) -> bool {
    p.stages.iter().any(|stage| stage_resource_heap_filter(stage).is_some())
}

fn details(out: &ObservedBindPlan) -> Vec<(u32, &str)> {
    out.unsupported.iter().map(|lost| (lost.table_slot_offset, lost.detail.as_str())).collect()
}

const ALL: ResourceHeapFilter = ResourceHeapFilter::ALL;
const BUFFERS: ResourceHeapFilter = ResourceHeapFilter { want_buffers: true, want_images: false, want_uavs: false, want_samplers: false };
const IMAGES: ResourceHeapFilter = ResourceHeapFilter { want_buffers: false, want_images: true, want_uavs: false, want_samplers: false };

/// The title lets a texture go, and a buffer of its begins at the very pointer. The slot still shows the texture's image, and what lies there now says nothing of it.
#[test]
fn an_ended_texture_is_the_image_of_its_slot_whatever_lies_where_it_was() {
    if !alone("lost::an_ended_texture_is_the_image_of_its_slot_whatever_lies_where_it_was") {
        return;
    }
    let mut b = Bench::new();
    let session = TempVeprof::start();
    let texture = texture(0x5C70_0000_0000, 0x5A70);
    let this = texture.this();
    let record = b.record(&View::Shader(this as usize, Some([28, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0])));
    let place = place_of(&mut b, record);
    let records = program(1, 1);
    b.set(TABLE, &[null(0)]);
    b.state.set_view(true, VIEW.into(), 0, 0);
    let mut out = kept(&mut b, &records);
    assert!(matches!(Shown::by(&record), Shown::View { stands: true, .. }));
    std::mem::forget(texture);
    crate::resource::test_ends_in_place(this);
    let mut buffer = [0u32; 14];
    (buffer[0], buffer[4], buffer[6], buffer[7], buffer[9]) = (1, 4096, 1, 1 | 1 << 16, 1);
    crate::resource::test_begins_in(this, 0x5C71_0000_0000, &buffer);
    assert!(crate::resource::buffer_bytes(this).is_some() && matches!(Shown::by(&record), Shown::View { stands: false, .. }));

    let (list, backend) = (b.list(), crate::backend::backend().expect("installed"));
    let mut named = BTreeSet::new();
    b.state.keep_picks(backend, &list, ShaderStageKind::Compute, BUFFERS, false, &[place], &mut named, &mut out);
    assert!(named.is_empty() && out.buffers.is_empty() && out.textures.is_empty(), "no buffer, so a stage that reads buffers alone gets no blame for it");
    b.state.keep_picks(backend, &list, ShaderStageKind::Compute, IMAGES, false, &[place], &mut named, &mut out);
    assert_eq!(out.textures.iter().map(|image| (image.table_slot_offset, image.texture.image(), image.title_gpu_va)).collect::<Vec<_>>(), [(place, ImageId::from_parts(0x5A70, 1), 0)]);
    assert!(out.unsupported.is_empty() && named == BTreeSet::from([place]), "{:?}", out.unsupported);
    drop(session);
}

/// Memory whose view ended has nothing that says how much of it a shader reads.
#[test]
fn an_ended_view_of_memory_is_said_by_name() {
    if !alone("lost::an_ended_view_of_memory_is_said_by_name") {
        return;
    }
    let mut b = Bench::new();
    let session = TempVeprof::start();
    let at = b.buffer(4096, 0x3c);
    let mut record = b.record(&typed(at, 64));
    // The key of no view there ever was.
    [record[6], record[7]] = [u32::MAX, 1];
    assert!(!matches!(Says::of(&record), Says::Nothing | Says::Slot(_)) && matches!(Shown::by(&record), Shown::Ended));
    let place = place_of(&mut b, record);
    let records = program(1, 3);
    b.set(TABLE, &[record, null(0), null(0)]);
    b.state.set_view(true, VIEW.into(), 0, 0);
    let mut out = kept(&mut b, &records);
    assert_eq!(details(&out), [(0, "records_view_ended")], "of a table");
    out.unsupported.clear();
    let (list, backend) = (b.list(), crate::backend::backend().expect("installed"));
    b.state.keep_picks(backend, &list, ShaderStageKind::Compute, ALL, false, &[place], &mut BTreeSet::new(), &mut out);
    assert_eq!(details(&out), [(place, "records_view_ended")], "of a place picked");
    drop(session);
}

/// A view goes on past the memory that was found: kept as far as it goes, and the rest said with its address and bytes.
#[test]
fn a_view_longer_than_its_memory_is_kept_and_said_to_be_short() {
    if !alone("lost::a_view_longer_than_its_memory_is_kept_and_said_to_be_short") {
        return;
    }
    let mut b = Bench::new();
    let session = TempVeprof::start();
    let at = b.buffer(1 << 16, 0x3c);
    let whole = crate::shadow::find(at, 1 << 16).expect("a copy").buffer;
    let list = b.list();
    let records = program(1, 1);
    b.set(TABLE, &[null(0)]);
    b.state.set_view(true, VIEW.into(), 0, 0);
    let mut out = kept(&mut b, &records);
    let place = At { stage: ShaderStageKind::Compute, from: CaptureSourceMode::Table, root: 0, entry: 3 };
    let view = View::Constant(at, 256);
    keep_memory(&list, place, &view, at, &Source { buffer: whole, offset: 0, left: 64, copy: None }, &mut out);
    assert_eq!(out.buffers.iter().map(|kept| (kept.table_slot_offset, kept.byte_len)).collect::<Vec<_>>(), [(3, 64)]);
    assert_eq!(out.unsupported.iter().map(|lost| (lost.detail.as_str(), lost.title_gpu_va, lost.requested_bytes)).collect::<Vec<_>>(), [("records_view_shortened", at + 64, 192)]);
    drop(session);
}

/// The module decides, and not what the title says of the program: one with a table read by a computed index picks nothing of the heap. And of a program that says it reads buffers alone, a place with an image is said by name.
#[test]
fn the_module_says_who_is_probed_and_a_place_no_stage_reads_is_named() {
    if !alone("lost::the_module_says_who_is_probed_and_a_place_no_stage_reads_is_named") {
        return;
    }
    let mut b = Bench::new();
    let session = TempVeprof::start();
    let image = texture(0x5C70_0000_0000, 0x5A70);
    let record = b.record(&View::Shader(image.this() as usize, Some([28, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0])));
    let place = place_of(&mut b, record);
    b.state.set_view(true, VIEW.into(), 0, 0);
    let table = [null(0)];
    let [mut dynamic, mut buffers] = [1, 2].map(|id| program(id, 1));
    let says = |heap| crate::pipeline::interface::tests::says_of_heap("compute", "2b00000000000001", heap);
    dynamic.stages[0].shader = says(FssmDynamicHeapAccess { dynamic_table_mask: 1, dynamic_table_read: true, ..FssmDynamicHeapAccess::NONE });
    buffers.stages[0].shader = says(FssmDynamicHeapAccess { read_buffer: true, ..FssmDynamicHeapAccess::NONE });
    assert!(title_says_it_picks(&dynamic) && title_says_it_picks(&buffers));

    *b.backend.heap_reads.lock().unwrap() = (Ok(false), true);
    assert_eq!(dispatches(&mut b, &dynamic, &table, &[], |_| ()), dynamic.id, "no probe in its place");
    assert!(b.backend.probes.lock().unwrap().is_empty());
    *b.backend.heap_reads.lock().unwrap() = (Ok(true), true);
    let marks: &'static [u32] = Box::leak(Box::new([place]));
    for _ in 0..2 {
        dispatches(&mut b, &buffers, &table, marks, |_| ());
    }
    let read = session.finish_and_read_strict();
    let of = |p: &HostPipeline| -> Vec<Vec<(u32, String)>> {
        let samples = read.capture.pipeline_inputs.iter().filter(|sample| sample.pipeline_id == p.id.raw());
        samples.map(|sample| sample.unsupported_bindings.iter().map(|lost| (lost.table_slot_offset, read.strings.resolve(lost.detail_id).unwrap_or_default().to_owned())).collect()).collect()
    };
    assert_eq!(of(&dynamic), [vec![]], "recorded at its first dispatch, with nothing lost");
    assert_eq!(of(&buffers), [vec![(place, "records_place_no_stage_takes".to_owned())]]);
}

/// A place the title wrote null and one it never wrote are both empty by name, in the file too; and who picks from the view heap may pick samplers, so the sampler heap goes with it.
#[test]
fn null_places_a_draw_picks_and_the_samplers_beside_them_are_in_the_file() {
    if !alone("lost::null_places_a_draw_picks_and_the_samplers_beside_them_are_in_the_file") {
        return;
    }
    let mut b = Bench::new();
    let session = TempVeprof::start();
    let samplers = Box::leak(vec![0u128; 8].into_boxed_slice()).as_mut_ptr() as u64;
    let samplers = Box::leak(crate::descriptor::test_sampler_heap_at(samplers, 8));
    crate::descriptor::test_register(samplers);
    let view_heap = std::ptr::from_ref(b.state.view_heap().expect("the bench's")) as This;
    b.state.set_heaps(&[view_heap, std::ptr::from_ref(samplers) as This]);
    let words = [0x15, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 10.0f32.to_bits()];
    crate::descriptor::create_sampler(std::ptr::null(), &words, samplers.handle(3).expect("a place"));
    let mut places = vec![place_of(&mut b, null(0)), 900];
    places.sort_unstable();
    assert_ne!(places[0], places[1]);
    let marks: &'static [u32] = Box::leak(places.into_boxed_slice());
    b.state.set_view(true, VIEW.into(), 0, 0);
    let [mut picks, plain] = [1, 2].map(|id| program(id, 1));
    picks.stages[0].shader = crate::pipeline::interface::tests::says_of_heap("compute", "2b00000000000001", FssmDynamicHeapAccess { read_buffer: true, ..FssmDynamicHeapAccess::NONE });
    *b.backend.heap_reads.lock().unwrap() = (Ok(true), true);
    for _ in 0..2 {
        dispatches(&mut b, &picks, &[null(0)], marks, |_| ());
    }
    *b.backend.heap_reads.lock().unwrap() = (Ok(false), true);
    dispatches(&mut b, &plain, &[null(0)], &[], |_| ());
    let read = session.finish_and_read_strict();
    let of = |p: &HostPipeline| {
        let [sample] = read.capture.pipeline_inputs.iter().filter(|sample| sample.pipeline_id == p.id.raw()).collect::<Vec<_>>()[..] else { panic!("one sample of each") };
        assert!(sample.unsupported_bindings.is_empty(), "{:?}", sample.unsupported_bindings);
        let nulls: Vec<u32> = sample.records.as_ref().expect("on records").nulls.iter().filter(|null| null.source() == BindingSourceKind::ResourceHeap).map(|null| null.entry).collect();
        let samplers: Vec<_> = sample.bindings.iter().map(|bound| (bound.source(), bound.table_slot_offset, bound.sampler_words.clone())).collect();
        (nulls, samplers)
    };
    assert_eq!(of(&picks), (marks.to_vec(), vec![(BindingSourceKind::SamplerHeap, 3, words.to_vec())]));
    assert_eq!(of(&plain), (vec![], vec![]));
}

/// So with a list of draws too: whether a listed draw is first run to learn its places goes by the module. Else one whose title says too much would be run for that again and again, and never recorded.
#[test]
fn the_module_says_which_listed_draw_has_places_to_learn() {
    if !alone("lost::the_module_says_which_listed_draw_has_places_to_learn") {
        return;
    }
    let mut b = Bench::new();
    let hashes = ["2b00000000000001", "2b00000000000002"];
    let session = TempVeprof::start_selecting(&format!("vesuvite-capture-draws 1\n{} -\n{} -\n", hashes[0], hashes[1]));
    let reads_a_table = FssmDynamicHeapAccess { dynamic_table_mask: 1, dynamic_table_read: true, ..FssmDynamicHeapAccess::NONE };
    for (id, title, module) in [(1, reads_a_table, false), (2, FssmDynamicHeapAccess::NONE, true)] {
        let mut draw = program(id, 1);
        // The bench has the code of a dispatch alone. Its module is asked once and the answer kept, so the draw made of it has that one.
        *b.backend.heap_reads.lock().unwrap() = (Ok(module), true);
        assert_eq!(picks(&draw), Some(module));
        draw.compute = false;
        draw.stages[0].shader = crate::pipeline::interface::tests::says_of_heap("vertex", hashes[id as usize - 1], title);
        assert_eq!(title_says_it_picks(&draw), !module, "the title says the other thing");
        // The first frames only look for the largest draw.
        let ticket = (0..20).find_map(|_| {
            crate::host::micro_capture::advance_frame_for_test(1);
            let list = b.list();
            let cmd = list.recording().cmd();
            let _scope = begin_op_scope(list.id(), cmd);
            b.state.wants_pair_capture(list.id(), cmd, &draw).then(|| crate::host::micro_capture::active_pair_ticket(list.id(), cmd).expect("wanted").1)
        });
        assert_eq!(ticket.expect("a listed draw is wanted").learn, module);
    }
    drop(session);
}

/// A record may name a copy that the card reads, of memory this form of the program does not read itself. The bind sees to the copies it reads, so the recording has this one brought up to date with the list.
#[test]
fn a_copy_the_bind_did_not_see_to_is_brought_up_to_date_for_the_recording() {
    if !alone("lost::a_copy_the_bind_did_not_see_to_is_brought_up_to_date_for_the_recording") {
        return;
    }
    let mut b = Bench::new();
    let session = TempVeprof::start();
    let at = b.buffer(4096, 0x3c);
    let copy = crate::shadow::find(at, 4096).expect("a copy");
    let view = typed(at, 64);
    let mut record = b.record(&view);
    (record[0], record[1], record[4]) = (copy.gpu(at) as u32, (copy.gpu(at) >> 32) as u32, 7);
    assert!(matches!(Says::of(&record), Says::Memory { card, .. } if card == copy.gpu(at)));
    let records = program(1, 1);
    b.set(TABLE, &[null(0)]);
    b.state.set_view(true, VIEW.into(), 0, 0);
    let mut out = kept(&mut b, &records);
    let backend = crate::backend::backend().expect("installed");
    let place = At { stage: ShaderStageKind::Compute, from: CaptureSourceMode::Table, root: 0, entry: 7 };
    let steps = [true, false].map(|current| {
        let list = b.list();
        b.state.keep_record(backend, &list, place, &record, view.clone(), true, None, false, false, current, &mut out);
        list.refresh_steps_for_test().len()
    });
    assert_eq!((steps[0], steps[1] > 0, out.buffers.len()), (0, true, 2), "{:?}", out.unsupported);
    drop(session);
}
