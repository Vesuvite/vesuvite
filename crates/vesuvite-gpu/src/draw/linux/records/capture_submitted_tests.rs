//! What becomes of a recorded dispatch on its way over the card: the bytes are those of right before it, one the backend refuses is no sample, and a probe's buffers stay its own until the card is done with them.

use vesuvite_gpu_abi::{BufferId, QueueKind};
use vesuvite_perf_format::v1::DispatchKind;

use super::super::super::super::draw::micro_capture_tests::RecordingMicroCaptureBackend;
use super::*;
use crate::host::micro_capture::{PROBE_BITSET_BYTES, capture_window_open, reserved_quota_for_test};

const WRITTEN: u8 = 0;
const READ: u8 = 1;

/// A program that writes a root view and reads another.
fn writes_and_reads(id: u32) -> HostPipeline {
    let roots = place_roots([(WRITTEN, RootKind::View), (READ, RootKind::View)]).unwrap();
    let mut p = on(id, StagePlan::seal(Side::Compute, roots, vec![], None, 0).unwrap());
    p.stages[0].spv.root_bindings = vec![RootBinding { slot: WRITTEN, kind: RootDescKind::Uav }, RootBinding { slot: READ, kind: RootDescKind::Srv }];
    p
}

fn new_list() -> HostList {
    HostList::new(crate::backend::backend().expect("installed").create_cmd_list(QueueKind::Graphics, true).unwrap())
}

fn runs(list: &HostList) {
    let host = crate::host::host().expect("a host");
    host.execute(&[list]);
    host.reap_in_flight();
    assert_eq!(host.micro_capture_hub().live_staging_bytes(), 0);
}

fn bytes_of(sample: &v1::PipelineInputSample, source: BindingSourceKind) -> &v1::BoundResourceInput {
    sample.bindings.iter().find(|bound| bound.source() == source).expect("kept")
}

/// Behind the title's write before it, and ahead of its own and of the next one; the same bytes twice are one blob.
#[test]
fn a_dispatch_is_recorded_with_the_bytes_of_right_before_it() {
    if !alone("submitted::a_dispatch_is_recorded_with_the_bytes_of_right_before_it") {
        return;
    }
    let mut b = Bench::new();
    let session = TempVeprof::start();
    let (written, read) = (b.buffer(256, 1), b.buffer(256, 0x44));
    let [of_written, of_read] = [written, read].map(|at| crate::shadow::find(at, 256).expect("a copy").buffer);
    let p = writes_and_reads(1);
    b.state.set_view(true, WRITTEN.into(), written, 256);
    b.state.set_view(true, READ.into(), read + 20, 64);
    let input: Vec<u8> = (0x70..0x70 + 64).collect();
    let backend = crate::backend::backend().expect("installed");
    for (before, own, after) in [(0x11, 0x22, 0x33), (0xBB, 0xCC, 0xEE), (0xBB, 0xDD, 0xFF)] {
        let list = new_list();
        let cmd = list.recording().cmd();
        b.backend.record_gpu_write(cmd, of_written, 0, vec![before; 256]);
        b.backend.record_gpu_write(cmd, of_read, 20, input.clone());
        b.backend.queue_rmw_mutation(of_written, 0, vec![own; 256]);
        b.state.dispatch_pipeline(backend, &list, cmd, &p, 2, 1, 1, false);
        b.backend.record_gpu_write(cmd, of_written, 0, vec![after; 256]);
        b.backend.take_events();
        runs(&list);
        assert_eq!(b.backend.read_buffer(of_written, 0, 4), [after; 4]);
        let events = b.backend.take_events();
        let place = |what: &str, end: &str| events.iter().position(|event| event.starts_with(what) && event.ends_with(end)).unwrap_or_else(|| panic!("{what} {end}: {events:?}"));
        let write = format!("gpu_write:{}:", of_written.index());
        let order = [place(&write, &format!(":{before}")), place(&format!("copy:{}->", of_written.index()), ""), place("rmw:", &format!(":{own}")), place(&write, &format!(":{after}"))];
        assert!(order.is_sorted(), "{order:?}: {events:?}");
        next_capture_window();
    }
    let read = session.finish_and_read_strict();
    let samples = &read.capture.pipeline_inputs;
    assert_eq!(samples.iter().map(|sample| (sample.pipeline_id, sample.sample_index)).collect::<Vec<_>>(), [0, 1, 2].map(|index| (p.id.raw(), index)));
    for (sample, before) in samples.iter().zip([0x11u8, 0xBB, 0xBB]) {
        assert_eq!(bytes_of(sample, BindingSourceKind::RootUav).blob_sha256, content_hash(&[before; 256]));
        let input_kept = bytes_of(sample, BindingSourceKind::RootSrv);
        assert_eq!((input_kept.byte_offset, input_kept.byte_len, &input_kept.blob_sha256[..]), (20, 64, &content_hash(&input)[..]), "from the exact address, as the card reads it");
    }
    let blobs: BTreeSet<&[u8]> = samples.iter().flat_map(|sample| sample.bindings.iter().map(|bound| &bound.blob_sha256[..])).collect();
    assert_eq!((blobs.len(), read.capture.input_blobs.len()), (3, 0), "two of the written view and one read, none in the file itself");
}

/// Refused by the backend, direct and indirect: the list still goes, its copies live until it has, and no sample or place of the pipeline is used up. One without groups is no dispatch.
#[test]
fn a_refused_dispatch_is_no_sample_and_takes_no_place() {
    if !alone("submitted::a_refused_dispatch_is_no_sample_and_takes_no_place") {
        return;
    }
    let mut b = Bench::over(RecordingMicroCaptureBackend::new(2_147_483_647));
    crate::host::micro_capture::enable_legacy_pacer_for_test();
    let session = TempVeprof::start();
    crate::host::micro_capture::advance_frame_for_test(0);
    let (written, read, arguments) = (b.buffer(128, 0x31), b.buffer(128, 0x32), b.buffer(64, 0x11));
    let [of_written, of_arguments] = [(written, 128), (arguments, 64)].map(|(at, len)| crate::shadow::find(at, len).expect("a copy").buffer);
    b.state.set_view(true, WRITTEN.into(), written, 128);
    b.state.set_view(true, READ.into(), read, 64);
    let (direct, indirect) = (writes_and_reads(1), writes_and_reads(2));
    let host = crate::host::host().expect("a host");
    let backend = crate::backend::backend().expect("installed");
    let refused = |b: &mut Bench, p: &HostPipeline| {
        let list = new_list();
        let cmd = list.recording().cmd();
        if p.id == direct.id {
            b.backend.push_draw_result(false);
            b.state.dispatch_pipeline(backend, &list, cmd, p, 1, 1, 1, false);
        } else {
            b.backend.push_indirect_result(false);
            assert!(!b.state.execute_indirect_pipeline(backend, &list, p, (2, 12, 1), arguments, None));
        }
        assert_eq!((reserved_quota_for_test(p.id.raw()), b.backend.recorded_op_count(cmd), list.captures_for_test().0), (0, 0, 0));
        assert_eq!(list.fault_with(Some(backend)), None);
        assert!(host.micro_capture_hub().live_staging_bytes() > 0, "until the list is done");
        runs(&list);
        assert!(b.backend.was_submitted(cmd) && !capture_window_open(), "it was copied for, so the window is spent");
        next_capture_window();
    };
    refused(&mut b, &direct);
    refused(&mut b, &indirect);
    assert_eq!(session.finish_and_read_strict().capture.pipeline_inputs.len(), 0);

    let session = TempVeprof::start();
    crate::host::micro_capture::advance_frame_for_test(0);
    refused(&mut b, &direct);
    let list = new_list();
    let cmd = list.recording().cmd();
    b.backend.record_gpu_write(cmd, of_written, 0, vec![0x99; 128]);
    b.state.dispatch_pipeline(backend, &list, cmd, &direct, 1, 1, 1, false);
    runs(&list);
    next_capture_window();
    let list = new_list();
    let cmd = list.recording().cmd();
    b.backend.record_gpu_write(cmd, of_arguments, 0, vec![0x5A; 12]);
    assert!(b.state.execute_indirect_pipeline(backend, &list, &indirect, (2, 12, 1), arguments, None));
    runs(&list);
    let read = session.finish_and_read_strict();
    let [first, second] = &read.capture.pipeline_inputs[..] else { panic!("{} samples", read.capture.pipeline_inputs.len()) };
    assert_eq!((first.pipeline_id, first.sample_index, first.dispatch_kind()), (direct.id.raw(), 0, DispatchKind::Dispatch));
    assert_eq!(bytes_of(first, BindingSourceKind::RootUav).blob_sha256, content_hash(&[0x99; 128]));
    assert_eq!((second.pipeline_id, second.sample_index, second.dispatch_kind()), (indirect.id.raw(), 0, DispatchKind::DispatchIndirect));
    assert_eq!(second.dispatch_args, [2, 12, 1, 0, 1]);
    let kept = bytes_of(second, BindingSourceKind::IndirectArgs);
    assert_eq!((kept.byte_len, &kept.blob_sha256[..]), (12, &content_hash(&[0x5A; 12])[..]));

    let list = new_list();
    let cmd = list.recording().cmd();
    b.state.dispatch_pipeline(backend, &list, cmd, &direct, 1, 1, 1, false);
    assert!(!crate::host::micro_capture::is_active() && list.captures_for_test().0 == 0, "no recording, no sample");
}

/// The copies of a whole bitset on `list`, from and to.
fn of_bitsets(b: &Bench, list: &HostList) -> Vec<(BufferId, BufferId)> {
    let copies = b.backend.copies_of(list.unnamed());
    copies.into_iter().filter(|&(.., bytes)| bytes == PROBE_BITSET_BYTES).map(|(from, to, _)| (from, to)).collect()
}

/// The first dispatch learns which places are read, the second is recorded with those alone and holds the first to them: both over the same buffers, emptied before and read back behind.
#[test]
fn a_probe_and_the_dispatch_it_learned_for_use_the_same_buffers_and_keep_the_places_read() {
    if !alone("submitted::a_probe_and_the_dispatch_it_learned_for_use_the_same_buffers_and_keep_the_places_read") {
        return;
    }
    const READS: [u32; 3] = [1, 3, 4];
    let mut b = Bench::new();
    let session = TempVeprof::start();
    let textures: Vec<Arc<Placed>> = (0..6).map(|k| texture(0x5C70_0000_0000 + (u64::from(k) << 32), 0x5A70 + k)).collect();
    for shown in &textures {
        b.record(&View::Shader(shown.this() as usize, Some([28, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0])));
    }
    b.state.set_view(true, VIEW.into(), 0, 0);
    *b.backend.heap_reads.lock().unwrap() = (Ok(true), true);
    let p = program(1, 1);
    let backend = crate::backend::backend().expect("installed");
    let mut seen = Vec::new();
    for pass in 0..2 {
        let list = new_list();
        let cmd = list.recording().cmd();
        b.set(TABLE, &[null(0)]);
        b.backend.take_records_binds();
        b.state.dispatch_pipeline(backend, &list, cmd, &p, 1, 1, 1, false);
        let ran = b.backend.take_records_binds().pop().and_then(|bind| bind.pipeline).expect("a pipeline");
        assert_ne!(ran, p.id, "the probe runs in its place");
        let copies = of_bitsets(&b, &list);
        let [(empty, marked), (read, back)] = copies[..] else { panic!("{copies:?}") };
        assert!(marked == read && empty != marked && back != marked && back != empty, "{copies:?}");
        let (samples, probes) = list.captures_for_test();
        let [probe] = &probes[..] else { panic!("{} probes", probes.len()) };
        assert_eq!((samples, probe.discarded_before_draw, probe.verify_expected_slots.as_deref()), (pass, false, (pass == 1).then_some(&READS[..])));
        assert_eq!((probe.buffer, probe.readback_buffer), (marked, back));
        seen.push((ran, copies));
        // Nothing dispatches here: what the probe would mark comes with the copy that empties its buffer.
        let mut bits = vec![0u8; PROBE_BITSET_BYTES];
        READS.iter().for_each(|&place| bits[place as usize / 8] |= 1 << (place % 8));
        b.backend.on_card(empty, 0, &bits);
        runs(&list);
        next_capture_window();
    }
    assert_eq!(seen[0], seen[1]);
    let read = session.finish_and_read_strict();
    let [sample] = &read.capture.pipeline_inputs[..] else { panic!("{} samples", read.capture.pipeline_inputs.len()) };
    assert!(sample.unsupported_bindings.is_empty(), "{:?}", sample.unsupported_bindings);
    assert_eq!(sample.bindings.iter().map(|bound| (bound.source(), bound.table_slot_offset)).collect::<Vec<_>>(), READS.map(|place| (BindingSourceKind::ResourceHeap, place)), "and none of the others");
}

/// The emptying copy of a refused dispatch is on its list, so nobody else gets the buffers before the card is done with that; and what they hold then teaches nothing.
#[test]
fn a_refused_dispatch_keeps_its_probe_until_the_card_is_done_with_the_list() {
    if !alone("submitted::a_refused_dispatch_keeps_its_probe_until_the_card_is_done_with_the_list") {
        return;
    }
    let mut b = Bench::new();
    let _session = TempVeprof::start();
    b.state.set_view(true, VIEW.into(), 0, 0);
    *b.backend.heap_reads.lock().unwrap() = (Ok(true), true);
    let (first, second) = (program(1, 1), program(2, 1));
    let backend = crate::backend::backend().expect("installed");
    let dispatched = |b: &mut Bench, p: &HostPipeline| {
        assert!(capture_window_open());
        let list = new_list();
        let cmd = list.recording().cmd();
        b.set(TABLE, &[null(0)]);
        b.state.dispatch_pipeline(backend, &list, cmd, p, 1, 1, 1, false);
        list
    };
    b.backend.push_draw_result(false);
    let refused = dispatched(&mut b, &first);
    let copies = of_bitsets(&b, &refused);
    let probes = refused.captures_for_test().1;
    let [probe] = &probes[..] else { panic!("{} probes stay with the list", probes.len()) };
    assert!(probe.discarded_before_draw);
    assert_eq!(copies.iter().map(|&(_, to)| to).collect::<Vec<_>>(), [probe.buffer], "emptied, and not read back");

    next_capture_window();
    let meanwhile = dispatched(&mut b, &second);
    assert!(meanwhile.captures_for_test().1.is_empty() && of_bitsets(&b, &meanwhile).is_empty(), "the buffers are still the refused one's");

    b.backend.on_card(probe.readback_buffer, 0, &[0x80]);
    runs(&refused);
    next_capture_window();
    let again = dispatched(&mut b, &first);
    let (samples, probes) = again.captures_for_test();
    let [probe] = &probes[..] else { panic!("{} probes", probes.len()) };
    assert_eq!((samples, probe.discarded_before_draw, &probe.verify_expected_slots), (0, false, &None), "it has to learn anew");
}
