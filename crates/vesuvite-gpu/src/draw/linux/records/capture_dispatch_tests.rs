//! A list of programs to record names compute programs too.

use vesuvite_shader::FssmDynamicHeapAccess;

use super::*;
use crate::host::micro_capture::pairs::report_for_test;

/// How a frame sends the program of a line.
#[derive(Clone, Copy)]
enum Sent {
    Groups([u32; 3]),
    /// Its groups lie at this title address, where only the card reads them.
    ByTheCard(u64),
}

struct Line {
    p: HostPipeline,
    picks: bool,
    table: Vec<Words>,
    sent: Sent,
}

fn hash(id: u32) -> String {
    format!("2c{id:014x}")
}

/// A program of five table entries, named by `id` in the list.
fn named(id: u32) -> HostPipeline {
    let mut p = program(id, 5);
    p.stages[0].shader = crate::pipeline::interface::tests::says_of_heap("compute", &hash(id), FssmDynamicHeapAccess { read_buffer: true, read_image: true, known: true, ..FssmDynamicHeapAccess::NONE });
    p
}

fn start(ids: std::ops::RangeInclusive<u32>) -> TempVeprof {
    let lines: String = ids.map(|id| format!("{} - line {id}\n", hash(id))).collect();
    TempVeprof::start_selecting(&format!("{}\n{lines}", vesuvite_perf_format::DRAW_LIST_HEADER))
}

/// One frame with one dispatch of `line`, on a list of its own; a probe that runs in its place marks place 4.
fn frame(b: &mut Bench, line: &Line) {
    let host = crate::host::host().expect("a host");
    let backend = crate::backend::backend().expect("installed");
    crate::host::micro_capture::advance_frame_for_test(1);
    *b.backend.heap_reads.lock().unwrap() = (Ok(line.picks), true);
    let sim = Arc::downgrade(&b.backend);
    let marks: &'static [u32] = if line.picks { &[4] } else { &[] };
    *b.backend.at_records_bind.lock().unwrap() = Some(Arc::new(move || {
        let sim = sim.upgrade().expect("lives");
        let last = sim.probes.lock().unwrap().last().copied();
        if let Some((_, va)) = last.filter(|_| !marks.is_empty()) {
            sim.marks_places(va, marks);
        }
    }));
    let list = HostList::new(backend.create_cmd_list(vesuvite_gpu_abi::QueueKind::Graphics, true).unwrap());
    b.set(TABLE, &line.table);
    match line.sent {
        Sent::Groups([x, y, z]) => {
            let cmd = list.recording().cmd();
            b.state.dispatch_pipeline(backend, &list, cmd, &line.p, x, y, z, false);
        }
        Sent::ByTheCard(at) => assert!(b.state.execute_indirect_pipeline(backend, &list, &line.p, (2, 12, 1), at, None)),
    }
    host.execute(&[&list]);
    host.reap_in_flight();
    *b.backend.at_records_bind.lock().unwrap() = None;
}

/// `<hash> -` names a compute program: one whole dispatch of it comes out of the file, with what its module picked, and each line that has none says why.
#[test]
fn a_listed_dispatch_is_recorded_whole_or_its_line_says_why_not() {
    if !alone("listed::a_listed_dispatch_is_recorded_whole_or_its_line_says_why_not") {
        return;
    }
    let mut b = Bench::new();
    let session = start(1..=5);
    let (views, _textures) = views(&b);
    views.iter().flatten().for_each(|view| drop(b.record(view)));
    b.state.set_view(true, VIEW.into(), 0, 0);
    let arguments = b.buffer(16, 0);
    // SAFETY: 16 bytes of the bench's own, which nothing else writes.
    let write = |groups: [u32; 3]| unsafe { (arguments as *mut [u32; 3]).write_volatile(groups) };
    let output = b.rig.words(3);
    let read = b.rig.words(0);
    let whole = vec![read, output, null(0), null(0), null(0)];
    let line = |id: u32, picks, table: &[Words], sent| Line { p: named(id), picks, table: table.to_vec(), sent };
    let lines = [
        line(1, false, &whole, Sent::Groups([3, 2, 1])),
        line(2, true, &whole, Sent::Groups([1, 1, 1])),
        line(3, false, &[read, null(0), null(0), null(0), null(0)], Sent::Groups([1, 1, 1])),
        line(4, false, &whole, Sent::ByTheCard(arguments)),
    ];
    write([0, 1, 1]);
    for _ in 0..40 {
        lines.iter().for_each(|line| frame(&mut b, line));
    }
    let report = report_for_test();
    let kept: Vec<(bool, u64)> = report.listed.iter().map(|line| (line.kept, line.work)).collect();
    assert_eq!(kept, [(true, 6), (true, 1), (false, 0), (false, 0), (false, 0)], "{report:?}");
    assert!(report.listed[2].reason.contains("wrote nothing"), "{report:?}");
    assert_eq!(report.listed[4].reason, "never drawn");
    assert!(report.listed[3].draws >= 40 && report.not_recorded.iter().any(|why| why.reason == "the draw had no work"), "{report:?}");
    // The card now has groups for it.
    let arguments_copy = crate::shadow::find(arguments, 12).expect("the card's copy");
    write([4, 2, 1]);
    b.backend.on_card(arguments_copy.buffer, arguments_copy.offset(arguments) as usize, &[4u32, 2, 1].map(u32::to_le_bytes).concat());
    for _ in 0..20 {
        frame(&mut b, &lines[3]);
    }
    let report = report_for_test();
    assert_eq!((report.listed[3].kept, report.listed[3].work), (true, 8), "{report:?}");
    assert_eq!(b.backend.probes.lock().unwrap().len(), 1, "of the one that picks");

    let read = session.finish_and_read_strict();
    let of = |id: usize| -> Vec<&v1::PipelineInputSample> { read.capture.pipeline_inputs.iter().filter(|sample| sample.pipeline_id == lines[id - 1].p.id.raw()).collect() };
    assert_eq!([1, 2, 3, 4].map(|id| of(id).len()), [1, 1, 0, 1]);
    let [direct, picking, by_the_card] = [1, 2, 4].map(|id| of(id)[0]);
    assert_eq!((direct.dispatch_kind(), &direct.dispatch_args[..]), (v1::DispatchKind::Dispatch, &[3, 2, 1][..]));
    assert_eq!(by_the_card.dispatch_kind(), v1::DispatchKind::DispatchIndirect);
    assert!(by_the_card.bindings.iter().any(|bound| bound.source() == BindingSourceKind::IndirectArgs && !bound.blob_sha256.is_empty()));
    for sample in [direct, picking, by_the_card] {
        assert!(sample.records.is_some() && sample.pair.is_none() && sample.unsupported_bindings.is_empty(), "{sample:?}");
        assert!(sample.bindings.iter().any(|bound| bound.writable_uav && bound.byte_len > 0), "its output as it found it");
    }
    let picked: Vec<u32> = picking.records.as_ref().unwrap().picked.iter().map(|picked| picked.place).collect();
    assert_eq!((picked, picking.touched_heap_slots), (vec![4], Some(1)));
}

/// The title has a view at a place and the card finds null there: no lost input, but named, so that a replay leaves the place null too.
#[test]
fn a_place_the_card_finds_null_is_named_and_not_lost() {
    if !alone("listed::a_place_the_card_finds_null_is_named_and_not_lost") {
        return;
    }
    let mut b = Bench::new();
    let session = TempVeprof::start();
    let (views, _textures) = views(&b);
    views.iter().flatten().for_each(|view| drop(b.record(view)));
    b.set(TABLE, &[null(0)]);
    b.state.set_view(true, VIEW.into(), 0, 0);
    let records = program(1, 2);
    let mut out = kept(&mut b, &records);
    let mut record = b.rig.words(4);
    record[vesuvite_gpu_abi::view_record::WORD_SLOT] &= !SLOT_MASK;
    let Shown::View { view, stands } = Shown::by(&record) else { panic!("the title's view stands") };
    let (list, backend) = (b.list(), crate::backend::backend().expect("installed"));
    for from in [CaptureSourceMode::ResourceHeap, CaptureSourceMode::Table] {
        let at = At { stage: ShaderStageKind::Compute, from, root: 0, entry: 4 };
        b.state.keep_record(backend, &list, at, &record, view.clone(), stands, None, false, false, false, &mut out);
    }
    let said: Vec<(BindingSourceKind, &str)> = out.unsupported.iter().map(|lost| (lost.source, lost.detail.as_str())).collect();
    assert_eq!(said, [(BindingSourceKind::ResourceHeap, crate::host::micro_capture::HEAP_SLOT_NULL), (BindingSourceKind::TableSrv, "table_slot_bound_null")]);
    drop(session);
}
