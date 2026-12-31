//! Synthetic draws through the production claim, probe, copy, reap and publish code, read back from the written file.

use std::sync::Arc;

use vesuvite_gpu_abi::{
    BufferId, CmdListHandle, HostBackend, MemoryKind, MemoryPool, QueueKind, ShaderBytecode, ShaderStage, ShaderTarget, StageBindingSchema,
};
use vesuvite_perf_format::v1::{self, BindingSourceKind, PairRole, ShaderStageKind, UnsupportedBindingReason};
use vesuvite_perf_format::{MeshFamily, judge_pairs, validate_pipeline_inputs_with_store};

use super::super::probe_build::decide_probe;
use super::super::probe_state::ProbeBindRequest;
use super::super::test_support::{MockMicroCaptureBackend, TempVeprof};
use super::super::{
    DispatchCaptureMeta, HeapProbeBindDecision, ObservedBindPlan, ObservedBufferBinding, ObservedStageSnapshot, PROBE_BITSET_BYTES, PendingProbe,
    ProbeBindContext, UnsupportedBindingEntry, begin_op_scope_if_window_open, claim_bind_window, claim_pair_draw, plan_and_record_pass_capture,
};
use super::{DrawKey, DrawSeen, report_for_test};
use crate::host::linux::{Host, HostList};

const P: PairRole = PairRole::Prepass;
const G: PairRole = PairRole::Gbuffer;
const HEAP_SLOTS: u32 = 4096;
const MESH: u64 = 0x1600_0000_0000;

/// One synthetic draw: what it binds and what the GPU touches.
struct Draw {
    role: PairRole,
    mesh: BufferId,
    mesh_bytes: u64,
    view: BufferId,
    args: BufferId,
    /// Heap slots and the buffer each shows, `None` for a slot the title has cleared since.
    heap: Vec<(u32, Option<BufferId>)>,
    touched: Vec<u32>,
    lost: Option<ShaderStageKind>,
}

struct World {
    mock: &'static MockMicroCaptureBackend,
    host: &'static Host,
    session: TempVeprof,
    /// What the camera shows; it stands for the contents of the largest constant buffer.
    view: u64,
}

fn alone_in_a_child(test: &str) -> bool {
    const KEY: &str = "VSV_TEST_PAIR_RECORDER";
    if std::env::var_os(KEY).is_some() {
        return true;
    }
    let name = format!("host::linux::micro_capture::pairs::recorder_tests::{test}");
    let child = std::process::Command::new(std::env::current_exe().expect("test binary")).args(["--exact", &name, "--nocapture"]).env(KEY, "1").output();
    let child = child.expect("child test starts");
    let (out, err) = (String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    assert!(child.status.success() && out.contains("1 passed; 0 failed"), "{name}:\n{out}\n{err}");
    false
}

impl World {
    fn new() -> Self {
        Self::with("characters".to_owned())
    }

    fn with(pair_selection: String) -> Self {
        let mock = MockMicroCaptureBackend::install_e2e_global();
        let host = crate::host::host().expect("host over the mock");
        let config = v1::PipelineInputConfig {
            enabled: true,
            max_pass_bytes: 64 << 20,
            max_staging_pool_bytes: 256 << 20,
            pair_selection,
            ..Default::default()
        };
        let session = TempVeprof::start(Some(config));
        assert!(super::active(), "the session turned pair mode on");
        super::super::advance_frame_for_test(10);
        Self { mock, host, session, view: 10 }
    }

    fn buffer(&self, bytes: &[u8]) -> BufferId {
        let id = self.mock.create_buffer(MemoryKind::Card, MemoryPool::Diagnostics, bytes.len() as u64, false, false).expect("mock buffer");
        self.mock.write_buffer(id, 0, bytes);
        id
    }

    fn next_frame(&mut self) {
        super::super::advance_frame_for_test(1);
        crate::queue::present_for_test();
        self.view += 1;
    }

    /// The title's next frame lands without a draw of the selection, which decides over the pair of this one.
    fn land(&mut self) {
        self.next_frame();
        let list = HostList::new(self.mock.create_cmd_list(QueueKind::Graphics, true).expect("mock list"));
        let _ = list.recording().cmd();
        self.host.execute(&[&list]);
        self.host.reap_in_flight();
    }

    /// Records, submits and retires one draw as `State` does; `true` if it was saved.
    fn draw(&self, d: &Draw) -> bool {
        let cmd = self.mock.create_cmd_list(QueueKind::Graphics, true).expect("mock list");
        let list = HostList::new(cmd);
        let Some(mut scope) = begin_op_scope_if_window_open(list.id(), cmd) else { return false };
        let pipeline_id = 100 + d.role as u64;
        let (stage, hash) = (ShaderStageKind::Mesh, format!("{pipeline_id:016x}"));
        let seen = |frame| {
            Some(DrawSeen {
                op: 0,
                listed: None,
                frame,
                role: d.role,
                family: MeshFamily::Characters,
                pipeline: pipeline_id,
                needs_probe: true,
                key: DrawKey { size: 0, dispatch: false, depth_target: 5, meshes: vec![MESH + u64::from(d.mesh.index())], views: vec![self.view], instances: Vec::new() },
            })
        };
        let mut saved = false;
        if claim_pair_draw(list.id(), cmd, seen) {
            let request = ProbeBindRequest {
                empty_is_an_answer: false,
                variant: 0,
                list_id: list.id(),
                cmd,
                pipeline_id,
                pipeline_name: "pair_test",
                title_slot_limit: HEAP_SLOTS,
                compute: false,
            };
            let decision = decide_probe(self.host.micro_capture_hub(), self.mock, |p| self.mock.destroy_pipeline(p), request, [hash.as_str()], probe_builder);
            let slots = match decision {
                HeapProbeBindDecision::RunProbe(_) => None,
                HeapProbeBindDecision::RunVerifiedSnapshot { slots, .. } => Some(slots),
                HeapProbeBindDecision::Skip => return false,
            };
            let probe = scope.take_probe_context().expect("the probe is installed");
            if let Some(slots) = slots {
                saved = self.save(&list, cmd, d, stage, &hash, pipeline_id, &slots);
            }
            self.run_probe(&list, &mut scope, probe, &d.touched);
        }
        drop(scope);
        self.host.execute(&[&list]);
        self.host.reap_in_flight();
        saved
    }

    #[allow(clippy::too_many_arguments)]
    fn save(&self, list: &HostList, cmd: CmdListHandle, d: &Draw, stage: ShaderStageKind, hash: &str, pipeline_id: u64, slots: &[u32]) -> bool {
        let Some(ctx) = claim_bind_window(list.id(), cmd, pipeline_id, "pair_test", [hash]) else { return false };
        let mut plan = ObservedBindPlan::from_context(ctx);
        plan.stages.push(ObservedStageSnapshot { stage, shader_hash: hash.to_owned() });
        plan.raster_area = Some(Default::default());
        let bind = |source, slot, buffer: BufferId, len| ObservedBufferBinding {
            stage,
            source,
            root_slot: 0,
            table_slot_offset: slot,
            writable_uav: false,
            title_gpu_va: MESH + u64::from(buffer.index()),
            buffer,
            byte_offset: 0,
            byte_len: len,
            dxgi_format: 0,
            alias_barrier_needed: false,
            vb_stride: 0,
            buffer_shift: 0,
            buffer_stride: 0,
        };
        let lose = |stage, source, slot, detail: &str| UnsupportedBindingEntry {
            stage,
            source,
            root_slot: 0,
            table_slot_offset: slot,
            reason: UnsupportedBindingReason::UnprovenBufferBacking,
            title_gpu_va: 0,
            requested_bytes: 0,
            dxgi_format: 0,
            sample_count: 0,
            detail: detail.to_owned(),
        };
        plan.buffers.push(bind(BindingSourceKind::TableSrv, 0x54, d.mesh, d.mesh_bytes));
        plan.buffers.push(bind(BindingSourceKind::TableCbv, 5, d.view, 64));
        plan.buffers.push(bind(BindingSourceKind::IndirectArgs, 0, d.args, 12));
        // Every slot the probe expects is looked up when the draw is bound, touched or not.
        for &slot in slots {
            match d.heap.iter().find(|(s, _)| *s == slot) {
                Some((_, Some(buffer))) => plan.buffers.push(bind(BindingSourceKind::ResourceHeap, slot, *buffer, 64)),
                _ => plan.unsupported.push(lose(stage, BindingSourceKind::ResourceHeap, slot, "resource_heap_slot_mutated_to_null")),
            }
        }
        if let Some(lost) = d.lost {
            plan.unsupported.push(lose(lost, BindingSourceKind::TableSrv, 0x21, "test"));
        }
        let meta = DispatchCaptureMeta {
            dispatch_kind: v1::DispatchKind::DispatchMeshIndirect,
            dispatch_args: vec![10, 12, 1, 0, 0],
            topology: 4,
            quad_bits: 0,
            stencil_ref: 0,
            blend_constants: Vec::new(),
            pso_state_hash: 1,
            graphics_state: Some(Default::default()),
        };
        plan_and_record_pass_capture(self.host, self.mock, list, cmd, plan, meta)
    }

    /// The bits the instrumented shader would leave in the readback buffer.
    fn run_probe(&self, list: &HostList, scope: &mut super::super::MicroCaptureOpScope, probe: ProbeBindContext, touched: &[u32]) {
        let mut bits = vec![0u8; PROBE_BITSET_BYTES];
        for &slot in touched {
            bits[slot as usize / 8] |= 1 << (slot % 8);
        }
        self.mock.write_buffer(probe.readback_buffer, 0, &bits);
        let op = probe.op_token;
        list.push_probe_capture(PendingProbe::from_context_pre_draw(probe));
        scope.mark_probe_committed();
        list.activate_probe_capture(op);
    }

    /// Both draws of the mesh in one frame.
    fn both(&mut self, p: &Draw, g: &Draw) -> [bool; 2] {
        self.next_frame();
        let saved = [self.draw(p), self.draw(g)];
        self.land();
        saved
    }

    fn finish(self) -> (vesuvite_perf_format::ReadCapture, v1::PairCaptureReport) {
        let report = report_for_test();
        let lost: u64 = report.not_recorded.iter().map(|n| n.draws).sum();
        assert_eq!(report.prepass_draws + report.gbuffer_draws, report.recorded_draws + lost, "{report:?}");
        let (read, blobs) = self.session.finish_and_read_strict_with_store();
        validate_pipeline_inputs_with_store(&read.capture, Some(blobs.store())).expect("a valid file");
        let footer = read.capture.footers.last().expect("footer");
        assert_eq!(footer.pairs.as_ref(), Some(&report), "the footer says what the recorder counted");
        (read, report)
    }
}

type Builder = Box<dyn FnOnce(&dyn HostBackend, u64, u32) -> Result<Option<vesuvite_gpu_abi::ProbePipeline>, vesuvite_gpu_abi::BackendError> + Send>;

fn probe_builder() -> Builder {
    Box::new(|backend, va, max_slot| {
        let cs = ShaderBytecode::new(ShaderTarget::Spirv, ShaderStage::Compute, Arc::from([0u8; 4]), 1, None);
        let desc = vesuvite_gpu_abi::ComputePipelineDesc { cs, schema: StageBindingSchema::default(), cache_key: 1 };
        backend.create_probe_compute_pipeline(&desc, va, max_slot).map(Some)
    })
}

fn draws(w: &World, mesh_bytes: &[u8]) -> [Draw; 2] {
    let mesh = w.buffer(mesh_bytes);
    let args = w.buffer(&[1u32, 1, 1].map(u32::to_le_bytes).concat());
    let list = w.buffer(&[3; 64]);
    [P, G].map(|role| Draw {
        role,
        mesh,
        mesh_bytes: mesh_bytes.len() as u64,
        view: w.buffer(&[9; 64]),
        args,
        heap: vec![(0x96, Some(list))],
        touched: vec![0x96],
        lost: None,
    })
}

fn heap_slots(s: &v1::PipelineInputSample) -> Vec<u32> {
    s.bindings.iter().filter(|b| b.source == BindingSourceKind::ResourceHeap as i32).map(|b| b.table_slot_offset).collect()
}

#[test]
fn a_mesh_is_written_with_both_draws_whole() {
    if alone_in_a_child("a_mesh_is_written_with_both_draws_whole") {
        write_one_pair(8 << 20);
    }
}

#[test]
#[ignore = "copies and hashes 264 MiB several times"]
fn a_vertex_buffer_over_the_limit_of_single_passes_is_whole() {
    write_one_pair(264 << 20);
}

fn write_one_pair(mesh_bytes: u32) {
    let mut w = World::new();
    let limit = super::super::SESSION_STATE.lock().unwrap().max_pass_bytes;
    assert_eq!(limit, u64::MAX, "nothing of a pair is cut");
    let big: Vec<u8> = (0..mesh_bytes).map(|i| (i >> 12) as u8).collect();
    let [p, g] = draws(&w, &big);
    assert_eq!(w.both(&p, &g), [false; 2], "first sight");
    assert_eq!(w.both(&p, &g), [false; 2], "learning the slots");
    assert_eq!(w.both(&p, &g), [true; 2]);
    assert_eq!(w.both(&p, &g), [false; 2], "recorded once");
    assert_eq!(w.host.micro_capture_hub().pair_book.held_for_test(), 0);
    let (read, report) = w.finish();
    let samples = &read.capture.pipeline_inputs;
    let pairs = judge_pairs(samples);
    assert_eq!((samples.len(), pairs.len(), report.pairs, report.geometry_only_pairs), (2, 1, 1, 0));
    assert!(pairs[0].problems.is_empty() && !pairs[0].geometry_only, "{pairs:?}");
    for s in samples {
        assert_eq!(heap_slots(s), [0x96], "the meshlet list");
        assert!(s.unsupported_bindings.is_empty() && !s.truncated_by_pass_cap);
        assert!(s.bindings.iter().any(|b| b.table_slot_offset == 0x54 && b.byte_len == big.len() as u64));
        assert_eq!(s.raster_area, Some(Default::default()));
    }
}

#[test]
fn a_pair_with_one_incomplete_draw_is_not_written_and_says_why() {
    if !alone_in_a_child("a_pair_with_one_incomplete_draw_is_not_written_and_says_why") {
        return;
    }
    let mut w = World::new();
    let [p, mut g] = draws(&w, &[1; 4096]);
    g.lost = Some(ShaderStageKind::Mesh);
    w.both(&p, &g);
    w.both(&p, &g);
    assert_eq!(w.both(&p, &g), [true; 2], "the loss is known only afterwards");
    let hub = w.host.micro_capture_hub();
    assert_eq!((hub.pair_book.held_for_test(), hub.live_staging_bytes()), (0, 0), "the good half is freed too");
    let (read, report) = w.finish();
    assert!(read.capture.pipeline_inputs.is_empty());
    assert_eq!((report.pairs, report.recorded_draws), (0, 0));
    let count = |text: &str| report.not_recorded.iter().find(|n| n.reason.contains(text)).map(|n| n.draws);
    assert_eq!((count("a geometry input could not be saved"), count("its partner failed")), (Some(1), Some(1)), "{report:?}");
}

#[test]
fn a_pair_that_lost_only_a_pixel_input_is_written_and_marked() {
    if !alone_in_a_child("a_pair_that_lost_only_a_pixel_input_is_written_and_marked") {
        return;
    }
    let mut w = World::new();
    let [p, mut g] = draws(&w, &[1; 4096]);
    g.lost = Some(ShaderStageKind::Pixel);
    for _ in 0..3 {
        w.both(&p, &g);
    }
    let (read, report) = w.finish();
    assert_eq!((report.pairs, report.geometry_only_pairs), (1, 1));
    let pairs = judge_pairs(&read.capture.pipeline_inputs);
    assert!(pairs.len() == 1 && pairs[0].geometry_only && pairs[0].problems.is_empty(), "{pairs:?}");
}

#[test]
fn a_reused_heap_slot_counts_as_lost_only_if_the_draw_touched_it() {
    if !alone_in_a_child("a_reused_heap_slot_counts_as_lost_only_if_the_draw_touched_it") {
        return;
    }
    let mut w = World::new();
    let [mut p, mut g] = draws(&w, &[1; 4096]);
    let texture = w.buffer(&[5; 64]);
    for d in [&mut p, &mut g] {
        d.heap.push((0x700, Some(texture)));
        d.touched.push(0x700);
    }
    w.both(&p, &g);
    w.both(&p, &g);
    // The title clears slot 0x700 and moves the texture; the learned list still names it.
    for d in [&mut p, &mut g] {
        d.heap[1] = (0x700, None);
        d.touched.truncate(1);
    }
    assert_eq!(w.both(&p, &g), [true; 2]);
    let [mut p2, mut g2] = draws(&w, &[2; 4096]);
    for d in [&mut p2, &mut g2] {
        d.heap.push((0x700, Some(texture)));
        d.touched.push(0x700);
    }
    for _ in 0..2 {
        w.both(&p2, &g2);
    }
    for d in [&mut p2, &mut g2] {
        d.heap[1] = (0x700, None);
    }
    w.both(&p2, &g2);
    let (read, report) = w.finish();
    let samples = &read.capture.pipeline_inputs;
    assert_eq!(samples.len(), 2, "only the mesh that no longer reads the slot: {report:?}");
    for s in samples {
        assert_eq!(heap_slots(s), [0x96]);
        assert!(s.unsupported_bindings.is_empty(), "{:?}", s.unsupported_bindings);
    }
    assert!(report.not_recorded.iter().any(|n| n.reason.contains("a geometry input could not be saved")));
}

#[test]
fn a_slot_nobody_saved_fails_the_pair_and_the_next_try_has_it() {
    if !alone_in_a_child("a_slot_nobody_saved_fails_the_pair_and_the_next_try_has_it") {
        return;
    }
    let mut w = World::new();
    let [p, mut g] = draws(&w, &[1; 4096]);
    w.both(&p, &g);
    w.both(&p, &g);
    let new = w.buffer(&[8; 64]);
    g.heap.push((0x97, Some(new)));
    g.touched = vec![0x97];
    assert_eq!(w.both(&p, &g), [true; 2]);
    assert_eq!(w.both(&p, &g), [true; 2], "tried again with the slot");
    let (read, report) = w.finish();
    assert_eq!((report.pairs, read.capture.pipeline_inputs.len()), (1, 2));
    let gbuffer = read.capture.pipeline_inputs.iter().find(|s| s.pair.as_ref().is_some_and(|l| l.role() == G)).expect("g-buffer draw");
    assert_eq!(heap_slots(gbuffer), [0x97]);
}

#[test]
fn a_capture_without_a_matching_draw_says_so_and_empty_work_is_not_kept() {
    if !alone_in_a_child("a_capture_without_a_matching_draw_says_so_and_empty_work_is_not_kept") {
        return;
    }
    let mut w = World::new();
    assert_eq!(report_for_test().prepass_draws, 0);
    let [mut p, mut g] = draws(&w, &[1; 4096]);
    let nothing = w.buffer(&[0u32, 1, 1].map(u32::to_le_bytes).concat());
    (p.args, g.args) = (nothing, nothing);
    for _ in 0..3 {
        w.both(&p, &g);
    }
    let (read, report) = w.finish();
    assert!(read.capture.pipeline_inputs.is_empty());
    assert!(report.not_recorded.iter().any(|n| n.reason == "the draw had no work"), "{report:?}");
}

#[test]
fn without_a_pair_selection_nothing_of_this_runs() {
    let _guard = super::super::test_support::SessionTestGuard::new();
    let session = TempVeprof::start(Some(v1::PipelineInputConfig { enabled: true, ..Default::default() }));
    assert!(!super::active());
    assert_eq!(super::wants_draws(), None);
    let read = session.finish_and_read_strict();
    assert!(read.capture.footers.last().is_some_and(|f| f.pairs.is_none()));
}

#[test]
fn draws_the_title_submits_in_different_frames_are_not_a_pair() {
    if !alone_in_a_child("draws_the_title_submits_in_different_frames_are_not_a_pair") {
        return;
    }
    let mut w = World::new();
    let [p, g] = draws(&w, &[1; 4096]);
    w.both(&p, &g);
    w.both(&p, &g);
    // The camera rests and the title's own frame number stays the same, but a present lies between the draws.
    w.next_frame();
    assert!(w.draw(&p));
    crate::queue::present_for_test();
    assert!(w.draw(&g));
    assert_eq!(w.host.micro_capture_hub().pair_book.held_for_test(), 2, "undecided while the frame lasts");
    w.land();
    let hub = w.host.micro_capture_hub();
    assert_eq!((hub.pair_book.held_for_test(), hub.live_staging_bytes()), (0, 0));
    assert!(report_for_test().not_recorded.iter().any(|n| n.reason == "its partner was submitted in another frame" && n.draws == 2));
    assert_eq!(w.both(&p, &g), [true; 2], "tried again");
    let (read, report) = w.finish();
    let pairs = judge_pairs(&read.capture.pipeline_inputs);
    assert!(report.pairs == 1 && pairs.len() == 1 && pairs[0].problems.is_empty(), "{pairs:?}");
}

#[test]
fn a_probe_pipeline_outlives_the_capture_while_a_list_records_with_it() {
    if !alone_in_a_child("a_probe_pipeline_outlives_the_capture_while_a_list_records_with_it") {
        return;
    }
    let mut w = World::new();
    let [p, g] = draws(&w, &[1; 4096]);
    w.both(&p, &g);
    w.next_frame();
    let probe_of = |list: &HostList, scope: &mut super::super::MicroCaptureOpScope| {
        let cmd = list.recording().cmd();
        let seen = |frame| {
            let key = DrawKey { size: 0, dispatch: false, depth_target: 5, meshes: vec![MESH + u64::from(p.mesh.index())], views: vec![w.view], instances: Vec::new() };
            Some(DrawSeen { op: 0, listed: None, frame, role: P, family: MeshFamily::Characters, pipeline: 100 + P as u64, needs_probe: true, key })
        };
        assert!(claim_pair_draw(list.id(), cmd, seen));
        let pipeline_name = "pair_test";
        let request = ProbeBindRequest { empty_is_an_answer: false, variant: 0, list_id: list.id(), cmd, pipeline_id: 100 + P as u64, pipeline_name, title_slot_limit: HEAP_SLOTS, compute: false };
        let decision = decide_probe(w.host.micro_capture_hub(), w.mock, |p| w.host.retire_probe_pipeline_id(p), request, ["0"], probe_builder);
        assert!(matches!(decision, HeapProbeBindDecision::RunProbe(_)));
        scope.take_probe_context().expect("the probe is installed").probe_pipeline
    };
    let list = HostList::new(w.mock.create_cmd_list(QueueKind::Graphics, true).expect("mock list"));
    // `State::bind` starts recording before it asks for the probe.
    let _ = list.recording();
    let mut scope = begin_op_scope_if_window_open(list.id(), list.unnamed()).expect("a capture runs");
    let probe = probe_of(&list, &mut scope);
    let destroyed = || w.mock.destroyed_pipelines.lock().unwrap().contains(&probe);

    // The capture stops on another thread, and other submissions land.
    w.host.sync_probe_session(0);
    for _ in 0..3 {
        let other = HostList::new(w.mock.create_cmd_list(QueueKind::Graphics, true).expect("mock list"));
        let _ = other.recording().cmd();
        w.host.execute(&[&other]);
        w.host.reap_in_flight();
    }
    assert!(!destroyed(), "the open list may still bind it");
    drop(scope);
    w.host.execute(&[&list]);
    w.host.reap_in_flight();
    list.reset();
    w.host.reap_in_flight();
    assert!(destroyed(), "nothing holds it any longer");
}

#[test]
fn a_host_that_is_dropped_frees_the_copies_of_a_waiting_draw() {
    let _guard = super::super::test_support::SessionTestGuard::new();
    let mock = MockMicroCaptureBackend::new_leaked();
    let host = Host::create_with_backend(mock).expect("mock host");
    let staging = host.try_allocate_micro_capture_staging(mock, 4096).expect("staging");
    let buffer = staging.buffer();
    host.micro_capture_hub().pair_book.hold_for_test(super::super::PendingMicroCapture {
        peek: false,
        pixels: None,
        op_token: 1,
        session_id: 0,
        pipeline_id: 1,
        quota_active: false,
        cancelled: false,
        targeted: false,
        blob_dir: None,
        staging: Some(staging),
        slices: Vec::new(),
        pipeline_name: String::new(),
        stage_shader_hashes: Vec::new(),
        unsupported_details: Vec::new(),
        sample: v1::PipelineInputSample { pair: Some(Default::default()), ..Default::default() },
    });
    drop(host);
    assert_eq!(mock.destroy_count(buffer), 1);
}

/// Dispatches of a list, bound without a heap index: what each line's shader binds decides what becomes of it.
#[test]
fn a_listed_dispatch_is_kept_whole_or_its_line_says_why_not() {
    if !alone_in_a_child("a_listed_dispatch_is_kept_whole_or_its_line_says_why_not") {
        return;
    }
    const WHOLE: u64 = 0xa;
    const NULL_OUTPUT: u64 = 0xb;
    const RAYS: u64 = 0xc;
    const LOST: u64 = 0xd;
    let list = std::env::temp_dir().join(format!("vesuvite-dispatch-list-{}", std::process::id()));
    let shaders = [WHOLE, NULL_OUTPUT, RAYS, LOST];
    let lines: String = shaders.iter().map(|h| format!("{h:016x} -\n")).collect();
    std::fs::write(&list, format!("{}\n{lines}", vesuvite_perf_format::DRAW_LIST_HEADER)).expect("list file");
    let mut w = World::with(list.display().to_string());
    let _ = std::fs::remove_file(&list);
    let (input, output) = (w.buffer(&[7; 4096]), w.buffer(&[9; 4096]));
    let dispatch = |w: &World, listed: usize, shader: u64| {
        let cmd = w.mock.create_cmd_list(QueueKind::Compute, true).expect("mock list");
        let list = HostList::new(cmd);
        let Some(scope) = begin_op_scope_if_window_open(list.id(), cmd) else { return };
        let seen = |frame| {
            let key = DrawKey { size: 6, dispatch: true, ..DrawKey::default() };
            Some(DrawSeen { op: 0, listed: Some(listed), frame, role: PairRole::Unspecified, family: MeshFamily::Objects, pipeline: shader, needs_probe: false, key })
        };
        let hash = format!("{shader:016x}");
        if claim_pair_draw(list.id(), cmd, seen) {
            let ctx = claim_bind_window(list.id(), cmd, shader, "listed", [hash.as_str()]).expect("the ticket records");
            let mut plan = ObservedBindPlan::from_context(ctx);
            let stage = ShaderStageKind::Compute;
            plan.stages.push(ObservedStageSnapshot { stage, shader_hash: hash });
            let bind = |source, slot, buffer: BufferId, writable_uav| ObservedBufferBinding {
                stage,
                source,
                root_slot: 0,
                table_slot_offset: slot,
                writable_uav,
                title_gpu_va: MESH + u64::from(buffer.index()),
                buffer,
                byte_offset: 0,
                byte_len: 4096,
                dxgi_format: 0,
                alias_barrier_needed: false,
                vb_stride: 0,
                buffer_shift: 0,
                buffer_stride: 0,
            };
            let lose = |source, reason, detail: &str| UnsupportedBindingEntry {
                stage,
                source,
                root_slot: 1,
                table_slot_offset: 1,
                reason,
                title_gpu_va: 0,
                requested_bytes: 0,
                dxgi_format: 0,
                sample_count: 0,
                detail: detail.to_owned(),
            };
            plan.buffers.push(bind(BindingSourceKind::TableSrv, 0, input, false));
            plan.unsupported.push(lose(BindingSourceKind::TableUav, UnsupportedBindingReason::UnresolvedBacking, "table_slot_bound_null"));
            plan.unsupported.push(UnsupportedBindingEntry { root_slot: 0, table_slot_offset: 77, ..lose(BindingSourceKind::ResourceHeap, UnsupportedBindingReason::UnresolvedBacking, super::super::HEAP_SLOT_NULL) });
            if shader != NULL_OUTPUT {
                plan.buffers.push(bind(BindingSourceKind::TableUav, 2, output, true));
            }
            match shader {
                RAYS => plan.unsupported.push(lose(BindingSourceKind::RootSrv, UnsupportedBindingReason::AccelerationStructure, "rt_slot=0")),
                LOST => plan.unsupported.push(lose(BindingSourceKind::TableSrv, UnsupportedBindingReason::UnprovenBufferBacking, "test")),
                _ => {}
            }
            let meta = DispatchCaptureMeta {
                dispatch_kind: v1::DispatchKind::Dispatch,
                dispatch_args: vec![3, 2, 1],
                topology: 0,
                quad_bits: 0,
                stencil_ref: 0,
                blend_constants: Vec::new(),
                pso_state_hash: 1,
                graphics_state: None,
            };
            assert_eq!(plan_and_record_pass_capture(w.host, w.mock, &list, cmd, plan, meta), shader != RAYS && shader != LOST, "a known loss is not copied");
        }
        drop(scope);
        w.host.execute(&[&list]);
        w.host.reap_in_flight();
    };
    for _ in 0..40 {
        w.next_frame();
        for (listed, shader) in shaders.into_iter().enumerate() {
            dispatch(&w, listed, shader);
        }
    }
    let report = report_for_test();
    let (read, blobs) = w.session.finish_and_read_strict_with_store();
    validate_pipeline_inputs_with_store(&read.capture, Some(blobs.store())).expect("a valid file");
    let [sample] = &read.capture.pipeline_inputs[..] else { panic!("{report:?}") };
    assert_eq!((sample.pipeline_id, sample.pair.is_none(), sample.bindings.iter().filter(|b| b.writable_uav && b.byte_len == 4096).count()), (WHOLE, true, 1));
    let left: Vec<u32> = sample.unsupported_bindings.iter().map(|u| u.table_slot_offset).collect();
    assert_eq!((left, &sample.null_heap_slots[..]), (vec![1], &[77][..]), "a slot the shader found null is no lost input");
    let [whole, null, rays, lost] = &report.listed[..] else { panic!("{report:?}") };
    assert!(whole.kept && whole.work == 6, "{whole:?}");
    assert!(!null.kept && null.reason == "all its outputs were bound null, so it wrote nothing", "{null:?}");
    assert!(!rays.kept && rays.reason.contains("AccelerationStructure rt_slot=0"), "{rays:?}");
    assert!(!lost.kept && lost.reason.starts_with("1 input(s) could not be saved: 1x UnprovenBufferBacking test"), "{lost:?}");
    let tried = |what: &str| report.not_recorded.iter().find(|n| n.reason.contains(what)).map_or(0, |n| n.draws);
    assert_eq!(tried("no capture can hold"), 1, "a ray structure is not tried again");
}
