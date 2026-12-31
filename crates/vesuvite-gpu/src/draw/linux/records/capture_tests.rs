use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

use vesuvite_gpu_abi::push_plan::{RootKind, Side, Wanted, place_roots};
use vesuvite_gpu_abi::view_record::null;
use vesuvite_gpu_abi::ImageId;
use vesuvite_shader::emit_spirv::RootBinding;
use vesuvite_perf_format::v1::RootParameterKind;

use super::super::super::draw::micro_capture_tests::{TempVeprof, next_capture_window};
use super::super::live_tests::{Bench, TABLE, on, structured, typed, want};
use super::super::report::{F, N, counted, faulted};
use super::*;
use crate::host::micro_capture::{ObservedTextureBinding, begin_op_scope};
use crate::pipeline::host::TablePlan;
use crate::resource::Placed;

const CONSTANTS: u8 = 1;
const VIEW: u8 = 4;

fn alone(name: &str) -> bool {
    crate::test_child::run_in_isolated_child_with("VSV_TEST_RECORDS_CAPTURE", &format!("draw::linux::records::capture::tests::{name}"), |_| ())
}

fn table(entries: u32) -> TablePlan {
    let used = |entry: u32| vesuvite_shader::UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 8 * entry, lower_bound: entry, stride: 0, dwords: 8, user_data: 0, slot: TABLE };
    TablePlan {
        slot: TABLE,
        used: (0..entries).map(used).collect(),
        named: Vec::new(),
        named_bits: Vec::new(),
        indexed: Vec::new(),
        halves: Vec::new(),
        half_dwords: Vec::new(),
        slot_bits: Vec::new(),
        every_slot: false,
        #[cfg(feature = "diagnostics")]
        constant_reads: Vec::new(),
    }
}

/// A program on records that reads the first `entries` entries of a table, two root constants and a root view: with a plan word for all but the last two.
fn program(id: u32, entries: u32) -> HostPipeline {
    let roots = place_roots([(TABLE, RootKind::Table), (CONSTANTS, RootKind::Constants(2)), (VIEW, RootKind::View)]).unwrap();
    let wanted: Vec<Wanted> = (0..entries.saturating_sub(2) as u16).map(|entry| want(TABLE, entry, if entry == 2 { What::Constant { end: 128 } } else { What::Slot })).collect();
    let mut p = on(id, StagePlan::seal(Side::Compute, roots, wanted, None, 0).unwrap());
    p.stages[0].plan.tables.push(table(entries));
    p.stages[0].spv.root_bindings.push(RootBinding { slot: VIEW, kind: RootDescKind::Srv });
    p
}

/// What a recording is given of a bind of `p`, on a list of its own.
fn kept(b: &mut Bench, p: &HostPipeline) -> ObservedBindPlan {
    let list = b.list();
    let cmd = list.recording().cmd();
    let mut scope = begin_op_scope(list.id(), cmd);
    assert!(b.state.bind(&list, p, true));
    let plan = scope.take_captured_plan().expect("the recording asked for it");
    let dispatch = vesuvite_gpu_abi::DrawCall::Dispatch { x: 1, y: 1, z: 1 };
    assert!(b.state.flush_draw_call(crate::backend::backend().expect("installed"), cmd, dispatch));
    plan
}

/// Every binding by its place, all its fields told.
fn told(plan: &ObservedBindPlan) -> Vec<String> {
    let mut out: Vec<String> = plan.buffers.iter().map(|b| format!("{:02} {:02} {b:?}", b.root_slot, b.table_slot_offset)).collect();
    out.extend(plan.textures.iter().map(|t| {
        let shown = (t.first_mip, t.mip_count, t.first_slice, t.slice_count, t.plane, t.metadata_only, t.view_dxgi_format, t.component_mapping);
        format!("{:02} {:02} {:?} {:?} {:?} {} {:#x} {shown:?}", t.root_slot, t.table_slot_offset, t.stage, t.source, t.texture.image(), t.writable_uav, t.title_gpu_va)
    }));
    out.extend(plan.samplers.iter().map(|s| format!("{:02} {:02} {s:?}", s.root_slot, s.table_slot_offset)));
    out.extend(plan.unsupported.iter().map(|u| format!("{:02} {:02} {u:?}", u.root_slot, u.table_slot_offset)));
    out.sort();
    out
}

/// A 64x64 texture of the title's that shaders may write, whose image is made.
fn texture(address: u64, image: u32) -> Arc<Placed> {
    let mut desc = [0u32; 14];
    (desc[0], desc[2], desc[4], desc[6], desc[7], desc[8], desc[9], desc[12]) = (3, 0x1_0000, 64, 64, 1 | 1 << 16, 28, 1, 4);
    crate::resource::test_hosted_texture(address, &desc, ImageId::from_parts(image, 1))
}

/// The views of a table: a typed buffer, a structured one that begins 4 bytes into its descriptor, constants, a buffer shaders write, null, an image, one shaders write, and a buffer no plan word names.
fn views(b: &Bench) -> (Vec<Option<View>>, Vec<Arc<Placed>>) {
    let (first, second, third) = (b.buffer(4096, 0x3c), b.buffer(4096, 0x4c), b.buffer(4096, 0x5c));
    let View::Placed(_, resource, words) = structured(second, 16, 64) else { unreachable!() };
    let mut stores = [0; 16];
    (stores[1], stores[2], stores[4], stores[5]) = (1, 16, 64, 4);
    (stores[10], stores[11]) = (words[10], words[11]);
    let textures = vec![texture(0x5C70_0000_0000, 0x5A70), texture(0x5C71_0000_0000, 0x5A71)];
    let shown = |k: usize| textures[k].this() as usize;
    const WRITES: [u32; 10] = [28, 4, 0, 0, 0, 0, 0, 0, 0, 0];
    let views = vec![
        Some(typed(first, 64)),
        Some(structured(first, 1, 64)),
        Some(View::Constant(third, 256)),
        Some(View::Placed(true, resource, stores)),
        None,
        Some(View::Shader(shown(0), Some([28, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0]))),
        Some(View::Unordered(shown(1), 0, Some(WRITES))),
        Some(typed(third, 32)),
    ];
    (views, textures)
}

/// Every binding of one draw, and what the title bound it with.
#[test]
fn one_draw_recorded_on_records_keeps_every_binding_and_its_header() {
    if !alone("one_draw_recorded_on_records_keeps_every_binding_and_its_header") {
        return;
    }
    let mut b = Bench::new();
    let session = TempVeprof::start();
    let (views, _textures) = views(&b);
    let records = program(1, views.len() as u32);
    let at = |entry: usize| match views[entry].as_ref().expect("a view") {
        View::Constant(at, _) => *at,
        view => crate::descriptor::host::buffer_range(view).expect("a buffer").0,
    };
    let (first, second, third) = (at(0), at(3) - 64, at(2));
    let written: Vec<Words> = views.iter().map(|view| view.as_ref().map_or(null(0), |view| b.record(view))).collect();
    let title = b.set(TABLE, &written);
    b.state.set_constants(true, CONSTANTS.into(), &[7, 9], 0);
    let raw = b.buffer(4096, 0x6c);
    b.state.set_view(true, VIEW.into(), raw + 64, 512);
    let mut on_records = kept(&mut b, &records);
    // Memory the card has nowhere, which this form of the program does not read: the bind makes no copy of it, and the recording says so.
    let nowhere = on_records.unsupported.pop().expect("said");
    assert_eq!((nowhere.table_slot_offset, nowhere.detail.as_str()), (7, "records_no_buffer"));
    // Entry, kind, whether shaders write it, address, bytes with the shift, format, stride and shift.
    let buffer = |b: &ObservedBufferBinding| ((b.root_slot, b.table_slot_offset), b.source, b.writable_uav, b.title_gpu_va, b.byte_len, b.dxgi_format, b.buffer_stride, b.buffer_shift);
    let (table, view) = (u32::from(TABLE), u32::from(VIEW));
    let mut buffers: Vec<_> = on_records.buffers.iter().map(buffer).collect();
    buffers.sort_by_key(|bound| bound.0);
    use BindingSourceKind::{RootSrv, TableCbv, TableSrv, TableUav};
    assert_eq!(buffers, [
        ((table, 0), TableSrv, false, first, 256, 42, 4, 0),
        ((table, 1), TableSrv, false, first + 4, 260, 0, 4, 4),
        ((table, 2), TableCbv, false, third, 256, 0, 0, 0),
        ((table, 3), TableUav, true, second + 64, 256, 0, 4, 0),
        ((view, 0), RootSrv, false, raw + 64, 512, 0, 0, 0),
    ]);
    for bound in &on_records.buffers {
        let copy = crate::shadow::find(bound.title_gpu_va, 1).expect("a copy");
        assert_eq!((bound.buffer, bound.byte_offset + u64::from(bound.buffer_shift)), (copy.buffer, copy.offset(bound.title_gpu_va)));
    }
    let image = |t: &ObservedTextureBinding| (t.table_slot_offset, t.source, t.writable_uav, t.title_gpu_va, t.texture.image(), (t.first_mip, t.mip_count, t.first_slice, t.slice_count, t.plane), t.view_dxgi_format, t.component_mapping);
    let mut images: Vec<_> = on_records.textures.iter().map(image).collect();
    images.sort_by_key(|bound| bound.0);
    assert_eq!(images, [
        (5, TableSrv, false, 0x5C70_0000_0000, ImageId::from_parts(0x5A70, 1), (0, 1, 0, 1, 0), 28, 0x1688),
        (6, TableUav, true, 0x5C71_0000_0000, ImageId::from_parts(0x5A71, 1), (0, 1, 0, 1, 0), 28, 0),
    ]);
    let entries: Vec<u32> = on_records.buffers.iter().map(|buffer| buffer.table_slot_offset).chain(on_records.textures.iter().map(|image| image.table_slot_offset)).collect();
    assert_eq!(entries.len(), 7, "six views, one of an image no plan word names among them, and the root view: {entries:?} {:?}", on_records.unsupported);
    assert!(on_records.unsupported.is_empty());
    assert!(on_records.buffers.iter().any(|buffer| buffer.buffer_shift != 0), "one begins inside its descriptor");
    assert_eq!(on_records.stages[0].stage, ShaderStageKind::Compute);

    let said = on_records.records.expect("what the title bound");
    let root = |slot: u8, kind: RootParameterKind, title_address, constants: &[u32]| v1::RootParameterSnapshot { slot: slot.into(), kind: kind as i32, title_address, constants: constants.to_vec() };
    let mut roots = vec![root(TABLE, RootParameterKind::Table, title, &[]), root(CONSTANTS, RootParameterKind::Constants, 0, &[7, 9]), root(VIEW, RootParameterKind::View, raw + 64, &[])];
    roots.sort_by_key(|root| root.slot);
    assert_eq!((said.revision, said.roots, said.own_tables), (INTERFACE_REVISION, roots, vec![]));
    let plan = records.layout.plan().first.as_ref().unwrap();
    let push = &b.backend.take_records_binds().pop().expect("the bind").push;
    assert_eq!((said.push.as_slice(), said.pixel_start), (&push[..], 64));
    assert_eq!(said.push[usize::from(plan.root(CONSTANTS).unwrap().at)], 7);
    let module = &said.modules[0];
    assert_eq!(StagePlan::decode(&module.push_plan).as_ref(), Some(plan), "the plan can be read back");
    assert_eq!(module.push_plan_sha256, content_hash(&module.push_plan));
    let code = records.probe_compute_desc().expect("a module").cs;
    assert_eq!((module.module_sha256.as_slice(), module.replaced), (&content_hash(code.bytes())[..], false));
    drop(session);
}

/// Memory the card has in a copy, found at the bind, and one whose record names a slot of another image than its view shows by now.
#[test]
fn an_image_is_the_one_of_the_slot_and_not_of_the_view() {
    if !alone("an_image_is_the_one_of_the_slot_and_not_of_the_view") {
        return;
    }
    let mut b = Bench::new();
    let session = TempVeprof::start();
    let (old, new) = (texture(0x5C70_0000_0000, 0x5A70), texture(0x5C71_0000_0000, 0x5A71));
    let read = |texture: &Placed| View::Shader(texture.this() as usize, None);
    let filled = b.record(&read(&old));
    let other = b.record(&read(&new));
    let records = program(1, 3);
    // As a table filled before its view was written anew.
    let mut mixed = other;
    mixed[vesuvite_gpu_abi::view_record::WORD_SLOT] = filled[vesuvite_gpu_abi::view_record::WORD_SLOT];
    b.set(TABLE, &[filled, mixed]);
    b.state.set_view(true, VIEW.into(), 0, 0);
    let plan = kept(&mut b, &records);
    let images: Vec<ImageId> = plan.textures.iter().map(|image| image.texture.image()).collect();
    assert_eq!(images, [ImageId::from_parts(0x5A70, 1); 2]);
    drop(session);
}

/// What a probe marked is kept by the record that lies there: a stage gets the kinds it can read, and no blame for the others.
#[test]
fn a_picked_place_is_kept_as_the_heaps_binding_it_is() {
    if !alone("a_picked_place_is_kept_as_the_heaps_binding_it_is") {
        return;
    }
    let mut b = Bench::new();
    let session = TempVeprof::start();
    let (views, _textures) = views(&b);
    views.iter().flatten().for_each(|view| drop(b.record(view)));
    let records = program(1, 2);
    // A bind of the list, so that memory the card has nowhere has its copy.
    b.set(TABLE, &[null(0)]);
    b.state.set_view(true, VIEW.into(), 0, 0);
    let mut out = kept(&mut b, &records);
    assert!(out.buffers.is_empty() && out.textures.is_empty());
    let list = b.list();
    let backend = crate::backend::backend().expect("installed");
    let only = |buffers, images, uavs| ResourceHeapFilter { want_buffers: buffers, want_images: images, want_uavs: uavs, want_samplers: false };
    let mut named = BTreeSet::new();
    b.state.keep_picks(backend, &list, ShaderStageKind::Compute, only(true, false, false), false, &[0, 2, 3, 4, 5, 900], &mut named, &mut out);
    let of = |out: &ObservedBindPlan| -> Vec<(BindingSourceKind, u32)> { out.buffers.iter().map(|b| (b.source, b.table_slot_offset)).chain(out.textures.iter().map(|t| (t.source, t.table_slot_offset))).collect() };
    let lost: Vec<(u32, &str)> = out.unsupported.iter().map(|u| (u.table_slot_offset, u.detail.as_str())).collect();
    assert_eq!((of(&out), lost), (vec![], vec![(0, "records_no_buffer"), (2, "records_no_buffer")]), "nobody made the copies here, and the submission does");
    assert_eq!(named, BTreeSet::from([0, 2, 900]), "the others are of kinds this stage does not read");
    let nulls = |out: &ObservedBindPlan| -> Vec<(BindingSourceKind, u32)> { out.records.as_ref().unwrap().nulls.iter().filter(|null| null.source() == BindingSourceKind::ResourceHeap).map(|null| (null.source(), null.entry)).collect() };
    assert_eq!(nulls(&out), [(BindingSourceKind::ResourceHeap, 900)], "a place nobody wrote is empty by name");
    out.unsupported.clear();
    // The title ends the view of an image; the card still finds the image in the slot.
    let kept_slot = b.rig.words(4)[vesuvite_gpu_abi::view_record::WORD_SLOT];
    let mut record = b.rig.words(4);
    // The key of no view there ever was.
    [record[6], record[7]] = [u32::MAX, 1];
    assert!(matches!(Shown::by(&record), Shown::View { stands: false, .. }) && matches!(Says::of(&record), Says::Slot(slot) if slot == kept_slot & SLOT_MASK));
    b.state.keep_picks(backend, &list, ShaderStageKind::Compute, only(false, true, true), true, &[4, 5], &mut named, &mut out);
    assert_eq!(of(&out), [(BindingSourceKind::ResourceHeap, 4), (BindingSourceKind::ResourceHeap, 5)]);
    assert!(out.unsupported.is_empty() && out.textures[1].writable_uav && !out.textures[0].writable_uav);
    drop(session);
}

/// From the title's dispatch to the file: what it read, its bytes, and the counts at the end.
#[test]
fn a_dispatch_on_records_comes_out_of_the_file_whole_and_a_refused_one_is_counted() {
    if !alone("a_dispatch_on_records_comes_out_of_the_file_whole_and_a_refused_one_is_counted") {
        return;
    }
    let mut b = Bench::new();
    let session = TempVeprof::start();
    let at = b.buffer(4096, 0x3c);
    let written = [b.record(&typed(at, 64)), null(0), b.record(&View::Constant(at + 256, 256))];
    let records = program(1, 5);
    let host = crate::host::host().expect("a host");
    let backend = crate::backend::backend().expect("installed");
    let mut runs = |b: &mut Bench, p: &HostPipeline| {
        let list = HostList::new(backend.create_cmd_list(vesuvite_gpu_abi::QueueKind::Graphics, true).unwrap());
        b.set(TABLE, &written);
        let cmd = list.recording().cmd();
        b.state.dispatch_pipeline(backend, &list, cmd, p, 2, 3, 1, false);
        host.execute(&[&list]);
        host.reap_in_flight();
    };
    runs(&mut b, &records);
    let other = program(2, 5);
    let nowhere = b.buffer(4096, 0x4c);
    b.state.set_view(true, VIEW.into(), nowhere, 64);
    b.backend.refuse_buffers.store(true, Relaxed);
    runs(&mut b, &other);
    b.backend.refuse_buffers.store(false, Relaxed);
    assert_eq!(faulted(F::RootView), 1, "a root view whose memory the card has nowhere");
    let read = session.finish_and_read_strict();
    let [sample] = &read.capture.pipeline_inputs[..] else { panic!("{} samples", read.capture.pipeline_inputs.len()) };
    assert_eq!((sample.pipeline_id, &sample.dispatch_args[..], sample.quad_bits), (records.id.raw(), &[2, 3, 1][..], 0));
    assert!(sample.unsupported_bindings.is_empty(), "{:?}", sample.unsupported_bindings);
    assert_eq!(sample.bindings.iter().map(|b| (b.table_slot_offset, b.byte_len, b.title_gpu_va)).collect::<Vec<_>>(), [(0, 256, at), (2, 256, at + 256)]);
    let records = sample.records.as_ref().expect("bound on records");
    assert_eq!((records.push.len(), records.roots.len(), records.modules.len()), (64, 3, 1));
    let report = read.capture.footers.last().expect("a footer").records.expect("counts");
    assert_eq!((report.asked, report.whole, report.incomplete, report.refused), (2, 1, 0, 1));
}

/// Elements of 12 bytes that lie off those of the buffer: kept in the buffer over the same memory that has them on its own.
#[test]
fn elements_off_the_buffers_grid_are_kept_in_the_buffer_that_has_them() {
    if !alone("elements_off_the_buffers_grid_are_kept_in_the_buffer_that_has_them") {
        return;
    }
    const LINE: u64 = 64 << 10;
    let mut b = Bench::new();
    let session = TempVeprof::start();
    let at = b.buffer(4 * LINE as usize, 0x3c);
    let whole = crate::shadow::find(at, 4 * LINE).expect("a copy").buffer;
    let start = vesuvite_gpu_abi::address_map::ALIAS_POOL.at;
    let others = [1, 2].map(|line| (u64::from(line) * LINE, vesuvite_gpu_abi::BufferId::from_parts(0x5B00 + line, 1)));
    let copy = Arc::new(crate::shadow::Shadow::fixed(whole, start, start, 4 * LINE).card_only(others));
    let (base, list) = (start + LINE, b.list());
    let (mut resource, mut desc) = ([0; 14], [0; 16]);
    (resource[0], resource[4]) = (1, 12 * 66);
    (desc[0], desc[1], desc[4], desc[6]) = (6, 1, 2, 64);
    (desc[10], desc[11]) = (base as u32, (base >> 32) as u32);
    let view = View::Placed(false, resource, desc);
    let title = base + 24;
    assert_eq!(memory_of(&view), Some((title, 12 * 64)));
    let found = Source { buffer: whole, offset: copy.offset(title), left: copy.left(title), copy: Some(Arc::clone(&copy)) };
    let records = program(1, 1);
    b.set(TABLE, &[null(0)]);
    b.state.set_view(true, VIEW.into(), 0, 0);
    let mut out = kept(&mut b, &records);
    assert!(out.buffers.is_empty() && out.unsupported.is_empty(), "a bind of nothing");
    keep_memory(&list, At { stage: ShaderStageKind::Compute, from: CaptureSourceMode::Table, root: 0, entry: 0 }, &view, title, &found, &mut out);
    assert!(out.unsupported.is_empty(), "{:?}", out.unsupported);
    assert_eq!(out.buffers.iter().map(|kept| (kept.buffer, kept.byte_offset, kept.byte_len)).collect::<Vec<_>>(), [(others[0].1, 24, 12 * 64)]);
    drop(session);
}

/// The bind named another memory than the title's root view lies in now: the bytes there are not what the shaders read.
#[test]
fn a_root_view_the_bind_named_elsewhere_is_said_and_not_kept() {
    if !alone("a_root_view_the_bind_named_elsewhere_is_said_and_not_kept") {
        return;
    }
    let mut b = Bench::new();
    let session = TempVeprof::start();
    let records = program(1, 2);
    b.set(TABLE, &[null(0)]);
    let raw = b.buffer(4096, 0x6c);
    b.state.set_view(true, VIEW.into(), raw + 64, 512);
    let mut out = kept(&mut b, &records);
    assert_eq!(out.buffers.len(), 1, "as the bind named it");
    let (list, plan) = (b.list(), records.layout.plan());
    let mut bound = Bound::default();
    bound.views = vec![0; usize::from(VIEW) + 1];
    bound.views[usize::from(VIEW)] = 0x7777_0000;
    out.buffers.clear();
    b.state.keep_root_views(&list, &records.stages[0], plan, true, &bound, &mut out);
    assert!(out.buffers.is_empty());
    assert_eq!(out.unsupported.iter().map(|lost| lost.detail.as_str()).collect::<Vec<_>>(), ["records_root_view_elsewhere"]);
    drop(session);
}

/// What a draw of `p` binds and marks through the probe's route: `marks` are the places its shaders read. The pipeline that ran.
fn dispatches(b: &mut Bench, p: &HostPipeline, table: &[Words], marks: &'static [u32], before_it_goes: impl FnOnce(&mut Bench)) -> vesuvite_gpu_abi::PipelineId {
    let host = crate::host::host().expect("a host");
    let backend = crate::backend::backend().expect("installed");
    b.backend.take_records_binds();
    let sim = Arc::downgrade(&b.backend);
    *b.backend.at_records_bind.lock().unwrap() = Some(Arc::new(move || {
        let sim = sim.upgrade().expect("lives");
        let last = sim.probes.lock().unwrap().last().copied();
        if let Some((_, va)) = last {
            sim.marks_places(va, marks);
        }
    }));
    let list = HostList::new(backend.create_cmd_list(vesuvite_gpu_abi::QueueKind::Graphics, true).unwrap());
    b.set(TABLE, table);
    let cmd = list.recording().cmd();
    b.state.dispatch_pipeline(backend, &list, cmd, p, 1, 1, 1, false);
    before_it_goes(b);
    host.execute(&[&list]);
    host.reap_in_flight();
    *b.backend.at_records_bind.lock().unwrap() = None;
    next_capture_window();
    b.backend.take_records_binds().pop().and_then(|bind| bind.pipeline).unwrap_or(p.id)
}

/// The probe's route from the first draw to the file: one learns which places the program reads, the next is recorded with them and holds the first to it.
#[test]
fn a_program_that_picks_is_probed_learned_and_recorded_with_every_place_it_read() {
    if !alone("a_program_that_picks_is_probed_learned_and_recorded_with_every_place_it_read") {
        return;
    }
    let mut b = Bench::new();
    let session = TempVeprof::start();
    let (views, _textures) = views(&b);
    views.iter().flatten().for_each(|view| drop(b.record(view)));
    b.state.set_view(true, VIEW.into(), 0, 0);
    let table = [null(0)];
    let programs: Vec<HostPipeline> = (1..=6).map(|id| program(id, 1)).collect();
    let [picks, picks_nothing, refused, unprobed, plain, writes_on] = &programs[..] else { unreachable!() };
    let says = |b: &Bench, reads: Result<bool, String>, probes: bool| *b.backend.heap_reads.lock().unwrap() = (reads, probes);

    says(&b, Ok(true), true);
    let first = dispatches(&mut b, picks, &table, &[4, 900], |_| ());
    assert_ne!(first, picks.id, "a probe runs in its place");
    dispatches(&mut b, picks, &table, &[4, 900], |_| ());
    // One that touches a place nobody saved is not kept, and the next one saves that too.
    dispatches(&mut b, picks, &table, &[4, 5, 900], |_| ());
    dispatches(&mut b, picks, &table, &[4, 5, 900], |_| ());
    // One that touches less than was saved: neither the empty place nor the records of the others are said to be its own.
    dispatches(&mut b, picks, &table, &[5], |_| ());
    // The title writes a picked place anew between the draw and the submission.
    dispatches(&mut b, writes_on, &table, &[5], |_| ());
    dispatches(&mut b, writes_on, &table, &[5], |b| b.rig.copy(4, 5));
    // Its branch is never taken: an answer, and not a draw that did not run.
    for _ in 0..4 {
        dispatches(&mut b, picks_nothing, &table, &[], |_| ());
    }
    // Nobody can say which places these read.
    says(&b, Err("a place that cannot be named".into()), true);
    let ran = [0; 3].map(|_| dispatches(&mut b, refused, &table, &[], |_| ()));
    assert_eq!(ran, [refused.id; 3]);
    says(&b, Ok(true), false);
    for _ in 0..3 {
        dispatches(&mut b, unprobed, &table, &[], |_| ());
    }
    says(&b, Ok(false), false);
    dispatches(&mut b, plain, &table, &[], |_| ());

    let read = session.finish_and_read_strict();
    let of = |p: &HostPipeline| -> Vec<&v1::PipelineInputSample> { read.capture.pipeline_inputs.iter().filter(|sample| sample.pipeline_id == p.id.raw()).collect() };
    // The places of one sample: bound, missing, or empty by name; each once.
    let places = |sample: &v1::PipelineInputSample| -> Vec<u32> {
        let heap = BindingSourceKind::ResourceHeap;
        let bound = sample.bindings.iter().filter(|bound| bound.source() == heap).map(|bound| bound.table_slot_offset);
        let missing = sample.unsupported_bindings.iter().filter(|lost| lost.source() == heap).map(|lost| lost.table_slot_offset);
        let empty = sample.records.as_ref().unwrap().nulls.iter().filter(|null| null.source() == heap).map(|null| null.entry);
        let mut all: Vec<u32> = bound.chain(missing).chain(empty).collect();
        all.sort_unstable();
        all
    };
    let recorded: Vec<Vec<u32>> = of(picks).into_iter().map(places).collect();
    assert_eq!(recorded, [vec![4, 900], vec![4, 5, 900], vec![5]]);
    assert!(of(picks).iter().zip(&recorded).all(|(sample, places)| sample.records.as_ref().unwrap().picked.iter().map(|picked| picked.place).eq(places.iter().copied())), "each with its record");
    let details = |sample: &v1::PipelineInputSample| sample.unsupported_bindings.iter().filter(|lost| lost.table_slot_offset == 5 && lost.source() == BindingSourceKind::ResourceHeap).count();
    let [written_since] = of(writes_on)[..] else { panic!("{} samples", of(writes_on).len()) };
    assert_eq!((details(written_since), places(written_since)), (1, vec![5, 5]), "bound as it was, and said to be another by the time it went");
    assert!(of(picks_nothing).iter().all(|sample| places(sample).is_empty()) && !of(picks_nothing).is_empty(), "recorded, with nothing picked");
    assert!(of(refused).is_empty() && of(unprobed).is_empty() && of(plain).len() == 1);
    let report = read.capture.footers.last().expect("a footer").records.expect("counts");
    assert_eq!((report.modules_refused, report.probes_failed, report.code_missing), (1, 1, 0), "each program once: {report:?}");
}

/// A bind that finds its tables as it left them is answered from the one before; what the title set since is told all the same.
#[test]
fn a_reused_bind_is_recorded_with_what_the_title_set_since() {
    if !alone("a_reused_bind_is_recorded_with_what_the_title_set_since") {
        return;
    }
    let mut b = Bench::new();
    let session = TempVeprof::start();
    let records = program(1, 3);
    let at = b.buffer(4096, 0x3c);
    let table = [b.record(&typed(at, 64)), null(0), null(0)];
    b.set(TABLE, &table);
    b.state.set_view(true, VIEW.into(), 0, 0);
    let list = b.list();
    let cmd = list.recording().cmd();
    let mut plans = Vec::new();
    for constants in [[7, 9], [8, 9]] {
        b.state.set_constants(true, CONSTANTS.into(), &constants, 0);
        let mut scope = begin_op_scope(list.id(), cmd);
        assert!(b.state.bind(&list, &records, true));
        plans.push(scope.take_captured_plan().expect("the recording asked for it"));
        drop(scope);
        next_capture_window();
    }
    let push: Vec<_> = b.backend.take_records_binds().into_iter().map(|bind| bind.push).collect();
    assert_eq!(counted(N::Walks), 1, "the second is answered from the first");
    for (plan, (push, first)) in plans.iter().zip(push.iter().zip([7, 8])) {
        let said = plan.records.as_ref().expect("on records");
        assert_eq!((said.push.as_slice(), &said.roots.iter().find(|root| root.slot == CONSTANTS.into()).unwrap().constants[..]), (&push[..], &[first, 9][..]));
        assert_eq!(told(plan), told(&plans[0]));
        assert_eq!(said.push[usize::from(records.layout.plan().first.as_ref().unwrap().root(CONSTANTS).unwrap().at)], first, "what the shaders were given");
    }
    drop(session);
}

#[path = "capture_lost_tests.rs"]
mod lost;
#[path = "capture_submitted_tests.rs"]
mod submitted;
#[path = "capture_dispatch_tests.rs"]
mod listed;
#[path = "capture_tables_tests.rs"]
mod tables;
