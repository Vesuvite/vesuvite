//! What a recording keeps of draws: a vertex and a mesh pipeline, each with a pixel stage of its own plan.

use vesuvite_gpu_abi::push_plan::StagePlan;
use vesuvite_gpu_abi::ImageId;
use vesuvite_perf_format::content_hash;
use vesuvite_perf_format::v1::{BindingSourceKind, DispatchKind, RootParameterKind, ShaderStageKind};

use super::*;
use crate::descriptor::View;
use crate::draw::linux::draw::micro_capture_tests::{TempVeprof, next_capture_window};
use crate::host::micro_capture::begin_op_scope;

#[test]
fn a_draw_is_recorded_with_each_stages_own_plan_and_images() {
    if !alone(module_path!(), "a_draw_is_recorded_with_each_stages_own_plan_and_images") {
        return;
    }
    let code = programs();
    let mut b = with_workers();
    let session = TempVeprof::start();
    let mut desc = [0u32; 14];
    (desc[0], desc[2], desc[4], desc[6], desc[7], desc[8], desc[9], desc[12]) = (3, 0x1_0000, 64, 64, 1 | 1 << 16, 28, 1, 4);
    let image = ImageId::from_parts(0x5A70, 1);
    let texture = crate::resource::test_hosted_texture(0x5C70_0000_0000, &desc, image);
    let record = b.record(&View::Shader(texture.this() as usize, Some([28, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0])));
    for (pipe, first) in pipes(&code)[1..].iter().zip([ShaderStageKind::Vertex, ShaderStageKind::Mesh]) {
        let at = b.table(&[record]);
        let list = b.list();
        let cmd = list.recording().cmd();
        b.state.set_table(false, 0, at, bound(at, list.live_serial()));
        let mut scope = begin_op_scope(list.id(), cmd);
        assert!(b.state.bind(&list, pipe.host, false));
        let plan = scope.take_captured_plan().expect("the recording asked for it");
        drop(scope);
        let said = plan.records.as_ref().expect("on records");
        let stages = [first, ShaderStageKind::Pixel];
        assert_eq!(said.modules.iter().map(|module| module.stage()).collect::<Vec<_>>(), stages);
        let own = pipe.host.layout.plan();
        assert_eq!(said.modules.iter().map(|module| StagePlan::decode(&module.push_plan)).collect::<Vec<_>>(), [own.first.clone(), own.pixel.clone()]);
        assert_ne!(said.modules[0].module_sha256, said.modules[1].module_sha256);
        assert_eq!((said.first_end, said.pixel_start) != (0, 64), true, "both halves of the push words: {} {}", said.first_end, said.pixel_start);
        assert_eq!(said.roots.iter().map(|root| (root.slot, root.kind(), root.title_address)).collect::<Vec<_>>(), [(0, RootParameterKind::Table, at)]);
        assert_eq!(plan.textures.iter().map(|shown| (shown.stage, shown.table_slot_offset, shown.texture.image())).collect::<Vec<_>>(), stages.map(|stage| (stage, 0, image)));
        assert!(plan.unsupported.is_empty(), "{:?}", plan.unsupported);
        next_capture_window();
    }
    drop(session);
}

/// Runs one draw of `pipe` to `target` with its table at `at`, in a frame of its own; a probe that runs in its place marks `marks`.
fn draws(b: &Bench, pipe: &Pipe, target: u64, at: u64, marks: &'static [u32]) {
    let host = crate::host::host().expect("a host");
    crate::host::micro_capture::advance_frame_for_test(1);
    let sim = Arc::downgrade(&b.backend);
    *b.backend.at_records_bind.lock().unwrap() = Some(Arc::new(move || {
        let sim = sim.upgrade().expect("lives");
        let last = sim.probes.lock().unwrap().last().copied();
        if let Some((_, va)) = last {
            sim.marks_places(va, marks);
        }
    }));
    let list = crate::host::HostList::new(crate::backend::backend().expect("installed").create_cmd_list(vesuvite_gpu_abi::QueueKind::Graphics, true).unwrap());
    let mut state = State::default();
    state.set_heaps(&[heap_of(b)]);
    state.set_targets(&list, &[TargetRef::rtv(target)], TargetRef::default());
    state.set_topology(&list, 4);
    state.set_pipeline(pipe.title);
    state.set_table(false, 0, at, bound(at, list.live_serial()));
    if pipe.host.mesh { state.dispatch_mesh(&list, 1, 1, 1) } else { state.draw(&list, 3, 1, 0, 0) }
    host.execute(&[&list]);
    host.reap_in_flight();
    *b.backend.at_records_bind.lock().unwrap() = None;
}

fn hash(pipe: &Pipe, stage: usize) -> &str {
    &pipe.host.stages[stage].shader.hash
}

/// The replay's own way to a capture: one draw of each listed pipeline. One of these picks from the view heap, as its module says, so a draw is first run to learn which places.
#[test]
fn a_listed_draw_on_records_is_recorded_whether_its_module_picks_or_not() {
    if !alone(module_path!(), "a_listed_draw_on_records_is_recorded_whether_its_module_picks_or_not") {
        return;
    }
    let code = programs();
    let mut b = with_workers();
    let pipes = pipes(&code);
    let [_, plain, picks] = &pipes;
    let line = |pipe: &Pipe, note: &str| format!("{} {} {note}\n", hash(pipe, 0), hash(pipe, 1));
    let session = TempVeprof::start_selecting(&format!("vesuvite-capture-draws 1\n{}{}", line(plain, "picks nothing"), line(picks, "picks")));
    let target = graphics::target(graphics::texture(graphics::RGBA8, graphics::COLOR_TARGET), false).0;
    let at = b.table(&[vesuvite_gpu_abi::view_record::null(0)]);
    let report = within_looks(|| {
        for (pipe, reads) in [(plain, false), (picks, true)] {
            *b.backend.heap_reads.lock().unwrap() = (Ok(reads), true);
            draws(&b, pipe, target, at, &[900]);
        }
        let report = crate::host::micro_capture::pairs::report_for_test();
        (report.listed.iter().all(|listed| listed.kept) || report.listed.iter().any(|listed| listed.draws > 200)).then_some(report)
    });
    let report = report.expect("an end");
    assert!(report.listed.len() == 2 && report.listed.iter().all(|listed| listed.kept && listed.draws > 0), "{report:?}");
    assert_eq!(b.backend.probes.lock().unwrap().len(), 1, "of the one that picks");
    let read = session.finish_and_read_strict();
    let of = |pipe: &Pipe| read.capture.pipeline_inputs.iter().filter(|sample| sample.pipeline_id == pipe.host.id.raw()).collect::<Vec<_>>();
    let picked = |pipe: &Pipe| -> Vec<Vec<u32>> { of(pipe).iter().map(|sample| sample.records.as_ref().expect("on records").picked.iter().map(|picked| picked.place).collect()).collect() };
    assert_eq!((picked(plain), picked(picks)), (vec![vec![]], vec![vec![900]]));
}

/// A pair is of two draws of one mesh in one frame, matched by its buffers; on records none is kept yet, and the capture has to say that and not that none came.
#[test]
fn a_pair_on_records_is_refused_and_says_why() {
    if !alone(module_path!(), "a_pair_on_records_is_refused_and_says_why") {
        return;
    }
    let [_, vertex, _, pixel] = programs();
    // Another digest, so another program.
    let mut other = vertex.clone();
    other[4] ^= 1;
    let mut b = with_workers();
    let pipes = [&vertex, &other].map(|first| Pipe::graphics([first, &pixel], false, 1));
    let [prepass, gbuffer] = &pipes;
    let list = format!("vesuvite-capture-pairs 1\n{} prepass characters\n{} geometry characters\n{} pixel\n", hash(prepass, 0), hash(gbuffer, 0), hash(gbuffer, 1));
    let session = TempVeprof::start_selecting(&list);
    let at = b.table(&[vesuvite_gpu_abi::view_record::null(0)]);
    b.state.depth_resource = 5;
    b.state.index_buffer = Some(crate::draw::IndexView { address: 0x7100_0000, size: 64, format: 42 });
    // Some 30 frames go by before draws are matched without their camera.
    for _ in 0..60 {
        crate::host::micro_capture::advance_frame_for_test(1);
        for pipe in &pipes {
            let list = b.list();
            let cmd = list.recording().cmd();
            b.state.set_table(false, 0, at, bound(at, list.live_serial()));
            let mut scope = begin_op_scope(list.id(), cmd);
            assert!(b.state.bind(&list, pipe.host, false) && scope.take_captured_plan().is_none());
        }
    }
    let report = crate::host::micro_capture::pairs::report_for_test();
    let refused: u64 = report.not_recorded.iter().filter(|lost| lost.reason.contains("reads records")).map(|lost| lost.draws).sum();
    assert!(refused > 0 && report.recorded_draws == 0, "{report:?}");
    drop(session);
}

/// Nobody can say which places its module reads: its line in the list has the reason, and not that it was never drawn.
#[test]
fn a_listed_draw_that_cannot_be_recorded_says_why_in_its_line() {
    if !alone(module_path!(), "a_listed_draw_that_cannot_be_recorded_says_why_in_its_line") {
        return;
    }
    let code = programs();
    let mut b = with_workers();
    let pipes = pipes(&code);
    let pipe = &pipes[1];
    let session = TempVeprof::start_selecting(&format!("vesuvite-capture-draws 1\n{} {}\n", hash(pipe, 0), hash(pipe, 1)));
    let target = graphics::target(graphics::texture(graphics::RGBA8, graphics::COLOR_TARGET), false).0;
    let at = b.table(&[vesuvite_gpu_abi::view_record::null(0)]);
    *b.backend.heap_reads.lock().unwrap() = (Err("a place that cannot be named".into()), true);
    (0..20).for_each(|_| draws(&b, pipe, target, at, &[]));
    let report = crate::host::micro_capture::pairs::report_for_test();
    let [listed] = &report.listed[..] else { panic!("{report:?}") };
    assert!(listed.draws == 20 && !listed.kept && listed.reason.contains("nobody can say which places"), "{report:?}");
    drop(session);
}

/// The vertices and indices of a draw as the card has them right before it, from a segment of the title's list memory and from copies. One the backend refuses is no sample, and takes none of the pipeline's.
#[test]
fn a_draw_is_recorded_with_its_vertices_and_indices_and_a_refused_one_takes_no_place() {
    if !alone(module_path!(), "a_draw_is_recorded_with_its_vertices_and_indices_and_a_refused_one_takes_no_place") {
        return;
    }
    const LIST_MEMORY: u64 = 0x66_0000_0000;
    let code = programs();
    let mut b = with_workers();
    let pipe = &pipes(&code)[1];
    let (host, backend) = (crate::host::host().expect("a host"), crate::backend::backend().expect("installed"));
    let session = TempVeprof::start();
    let segment = backend.create_buffer(vesuvite_gpu_abi::MemoryKind::CardMapped, vesuvite_gpu_abi::MemoryPool::Copies, 1 << 16, true, false).unwrap();
    crate::fixed::insert_for_test(segment, backend.buffer_gpu_address(segment), LIST_MEMORY, 1 << 16);
    let (vertices, indices) = (b.buffer(64, 1), b.buffer(32, 2));
    let copy = |at, len| crate::shadow::find(at, len).expect("a copy").buffer;
    let (of_vertices, of_indices) = (copy(vertices, 64), copy(indices, 32));
    let target = graphics::target(graphics::texture(graphics::RGBA8, graphics::COLOR_TARGET), false).0;
    let at = b.table(&[vesuvite_gpu_abi::view_record::null(0)]);
    let quota = || crate::host::micro_capture::reserved_quota_for_test(pipe.host.id.raw());
    for (vertices, indexed, refused) in [(LIST_MEMORY + 0x100, false, true), (LIST_MEMORY + 0x100, false, false), (vertices, true, false)] {
        let list = crate::host::HostList::new(backend.create_cmd_list(vesuvite_gpu_abi::QueueKind::Graphics, true).unwrap());
        let cmd = list.unnamed();
        b.backend.record_gpu_write(cmd, segment, 0x100, vec![0x87; 64]);
        b.backend.record_gpu_write(cmd, of_vertices, 0, vec![0x91; 64]);
        b.backend.record_gpu_write(cmd, of_indices, 0, vec![0x92; 32]);
        let mut state = State::default();
        state.set_heaps(&[heap_of(&b)]);
        state.set_targets(&list, &[TargetRef::rtv(target)], TargetRef::default());
        state.set_topology(&list, 4);
        state.set_pipeline(pipe.title);
        state.set_table(false, 0, at, bound(at, list.live_serial()));
        state.set_vertex_buffers(0, &[crate::draw::VertexView { address: vertices, size: 64, stride: 16 }]);
        if refused {
            b.backend.push_draw_result(false);
        }
        if indexed {
            state.set_index_buffer(Some(&crate::draw::IndexView { address: indices, size: 32, format: vesuvite_gpu_abi::DxgiFormat::R16_UINT.0 }));
            state.draw_indexed(&list, 6, 1, 0, 0, 0);
        } else {
            state.draw(&list, 3, 1, 0, 0);
        }
        assert_eq!((quota() == 0, list.captures_for_test().0), (refused, usize::from(!refused)));
        assert_eq!(list.fault_with(Some(backend)), None);
        host.execute(&[&list]);
        assert!(b.backend.was_submitted(cmd));
        host.reap_in_flight();
        assert_eq!(host.micro_capture_hub().live_staging_bytes(), 0);
        next_capture_window();
    }
    let read = session.finish_and_read_strict();
    let samples: Vec<_> = read.capture.pipeline_inputs.iter().filter(|sample| sample.pipeline_id == pipe.host.id.raw()).collect();
    let [plain, indexed] = samples[..] else { panic!("{} samples", samples.len()) };
    assert_eq!((plain.sample_index, indexed.sample_index), (0, 1), "the refused one took no place");
    assert_eq!((plain.dispatch_kind(), &plain.dispatch_args[..], plain.topology, plain.stages.len()), (DispatchKind::Draw, &[3, 1, 0, 0][..], 4, 2));
    assert_eq!((indexed.dispatch_kind(), &indexed.dispatch_args[..], indexed.topology, indexed.stages.len()), (DispatchKind::DrawIndexed, &[6, 1, 0, 0, 0][..], 4, 2));
    let bytes = |sample: &vesuvite_perf_format::v1::PipelineInputSample, source: BindingSourceKind| {
        let found = sample.bindings.iter().find(|bound| bound.source() == source).expect("kept");
        (found.blob_sha256.clone(), found.dxgi_format)
    };
    let hash_of = |fill: u8, len: usize| content_hash(&vec![fill; len]).to_vec();
    assert_eq!(bytes(plain, BindingSourceKind::VertexBuffer).0, hash_of(0x87, 64), "of the list memory");
    assert_eq!(bytes(indexed, BindingSourceKind::VertexBuffer).0, hash_of(0x91, 64), "of the copy");
    assert_eq!(bytes(indexed, BindingSourceKind::IndexBuffer), (hash_of(0x92, 32), vesuvite_gpu_abi::DxgiFormat::R16_UINT.0));
}

/// Works with `pipes` one behind the other in one list and one render pass, in a frame of its own. How many of them the list has.
fn one_pass(b: &Bench, pipes: &[&Pipe], target: u64, at: [u64; 2]) -> usize {
    let host = crate::host::host().expect("a host");
    crate::host::micro_capture::advance_frame_for_test(1);
    let cmd = crate::backend::backend().expect("installed").create_cmd_list(vesuvite_gpu_abi::QueueKind::Graphics, true).unwrap();
    let list = crate::host::HostList::new(cmd);
    let mut state = State::default();
    state.set_heaps(&[heap_of(b)]);
    state.set_targets(&list, &[TargetRef::rtv(target)], TargetRef::default());
    state.set_topology(&list, 4);
    for (nth, pipe) in pipes.iter().enumerate() {
        // Each second one finds the table of the one before, and so the words it needs.
        let at = at[nth / 2 % 2];
        state.set_pipeline(pipe.title);
        state.set_table(pipe.host.compute, 0, at, bound(at, list.live_serial()));
        match (pipe.host.compute, pipe.host.mesh) {
            (true, _) => state.dispatch(&list, 1, 1, 1, false),
            (false, true) => state.dispatch_mesh(&list, 1, 1, 1),
            (false, false) => state.draw(&list, 3, 1, 0, 0),
        }
    }
    let worked = b.backend.recorded_op_count(cmd);
    host.execute(&[&list]);
    host.reap_in_flight();
    worked
}

/// Records with `listed` on the list, whose draws are never kept, and works with all pipelines in one pass. What became of the line, and whether some were lost.
fn recorded_beside_others(listed: usize, order: &[usize]) -> (vesuvite_perf_format::v1::PairCaptureReport, Vec<usize>) {
    let code = programs();
    let mut b = with_workers();
    b.backend.counts_pixels.store(true, std::sync::atomic::Ordering::Relaxed);
    let pipes = pipes(&code);
    let pipe = &pipes[listed];
    let pixel = if pipe.host.compute { "-" } else { hash(pipe, 1) };
    let session = TempVeprof::start_selecting(&format!("vesuvite-capture-draws 1\n{} {pixel}\n", hash(pipe, 0)));
    let target = graphics::target(graphics::texture(graphics::RGBA8, graphics::COLOR_TARGET), false).0;
    let at = [0, 1].map(|_| b.table(&[vesuvite_gpu_abi::view_record::null(0)]));
    *b.backend.heap_reads.lock().unwrap() = (Ok(false), true);
    let order: Vec<&Pipe> = order.iter().map(|&one| &pipes[one]).collect();
    let worked = (0..40).map(|_| one_pass(&b, &order, target, at)).collect();
    let report = crate::host::micro_capture::pairs::report_for_test();
    drop(session);
    (report, worked)
}

/// A recording must not change the frame. A listed draw that leaves no pixels is not kept, and those behind it are only counted; the count's answer drops the list's pipelines, so the next draw of the same pipeline has to name it again, and so has a dispatch.
#[test]
fn draws_and_dispatches_behind_a_draw_that_is_not_kept_all_run() {
    if !alone(module_path!(), "draws_and_dispatches_behind_a_draw_that_is_not_kept_all_run") {
        return;
    }
    const MESH: usize = 2;
    const COMPUTE: usize = 0;
    let order = [COMPUTE, COMPUTE, MESH, MESH, MESH, MESH, COMPUTE, MESH, COMPUTE, COMPUTE, MESH];
    let (report, worked) = recorded_beside_others(MESH, &order);
    let unseen = report.not_recorded.iter().find(|why| why.reason.contains("hardly any pixels")).map_or(0, |why| why.draws);
    assert!(!report.listed[0].kept && unseen > 5, "one whole copy that is not kept, then draws only counted: {report:?}");
    assert_eq!(worked, [order.len(); 40], "every draw and dispatch of every frame");
    assert_eq!([F::Backend, F::Forgotten].map(faulted), [0; 2], "the draw state knew it");
}

/// The same around a dispatch that wrote nothing: it is copied whole and not kept, again and again.
#[test]
fn dispatches_and_draws_behind_a_dispatch_that_is_not_kept_all_run() {
    if !alone(module_path!(), "dispatches_and_draws_behind_a_dispatch_that_is_not_kept_all_run") {
        return;
    }
    let order = [0, 0, 0, 2, 2, 0, 1, 1, 0, 0];
    let (report, worked) = recorded_beside_others(0, &order);
    let without = report.not_recorded.iter().find(|why| why.reason.contains("wrote nothing")).map_or(0, |why| why.draws);
    assert!(!report.listed[0].kept && without > 1, "{report:?}");
    assert_eq!(worked, [order.len(); 40], "every draw and dispatch of every frame");
    assert_eq!([F::Backend, F::Forgotten].map(faulted), [0; 2]);
}
