//! Asks for a draw's slot probe. A pair capture makes its probe pipelines on a thread: compiling one can take seconds, and the title waits for the draw.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use vesuvite_gpu_abi::{BackendError, CmdListHandle, HostBackend, PipelineId, ProbePipeline};

use super::pairs::{self, Outcome, Reason};
use super::probe_state::{HeapProbeBindDecision, ProbeBindRequest, ProbeBuild, ProbeManager, decide_heap_probe_on};
use super::{MicroCaptureHub, PROBE_MAX_SLOT};

/// Threads that make probe pipelines at once; each may take seconds and a core of the title's.
const MAX_PAIR_BUILDS: usize = 2;
/// As [`MAX_PAIR_BUILDS`], for a list: it may name a thousand pipelines, and the pace of the title does not matter then.
const MAX_LIST_BUILDS: usize = 8;

/// One of the places for a build; giving it up without a result, as a panic does, marks the pipeline failed.
struct BuildPlace {
    hub: Arc<MicroCaptureHub>,
    session_id: u64,
    pipeline_id: u64,
    lane: usize,
}

impl BuildPlace {
    fn done(self, made: Result<Option<ProbePipeline>, BackendError>) {
        self.hub.store_pair_probe(self.session_id, self.pipeline_id, self.lane, made);
    }
}

impl Drop for BuildPlace {
    fn drop(&mut self) {
        let mut mgr = self.hub.probe.lock().unwrap_or_else(|e| e.into_inner());
        mgr.end_build(self.session_id, self.pipeline_id);
    }
}

impl MicroCaptureHub {
    fn store_pair_probe(&self, session_id: u64, pipeline_id: u64, lane: usize, made: Result<Option<ProbePipeline>, BackendError>) {
        let mut mgr = self.probe.lock().unwrap_or_else(|e| e.into_inner());
        match made {
            Ok(Some(built)) => mgr.store_built(session_id, pipeline_id, lane, built),
            Ok(None) | Err(_) => {
                let error = made.err().map_or_else(|| "the pipeline has no probe description".to_owned(), |e| e.to_string());
                tracing::warn!(pipeline_id, error, "pair capture: probe pipeline not made, its meshes cannot be recorded");
                mgr.note_build(session_id, pipeline_id, ProbeBuild::Failed);
            }
        }
    }

    /// Whether the probe pipeline of `pipeline_id` is there; the first call starts making it.
    pub(super) fn ready_pair_probe<B>(
        self: &Arc<Self>,
        backend: &'static dyn HostBackend,
        session_id: u64,
        pipeline_id: u64,
        side: usize,
        builder: impl FnOnce() -> B,
    ) -> Result<(), Reason>
    where
        B: FnOnce(&dyn HostBackend, u64, u32) -> Result<Option<ProbePipeline>, BackendError> + Send + 'static,
    {
        let lock = || self.probe.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(known) = lock().pair_probe_state(session_id, pipeline_id) {
            return known;
        }
        // Held until the pipeline is stored, so a shutdown waits for the thread.
        let Some(op) = self.try_enter_backend_op() else { return Err(Reason::ProbePending) };
        let most = if pairs::of_a_list() { MAX_LIST_BUILDS } else { MAX_PAIR_BUILDS };
        let lane = {
            let mut mgr = lock();
            if let Some(known) = mgr.pair_probe_state(session_id, pipeline_id) {
                return known;
            }
            if !mgr.begin_build(pipeline_id, most) {
                return Err(Reason::ProbePending);
            }
            mgr.next_pair_lane(side)
        };
        let place = BuildPlace { hub: Arc::clone(self), session_id, pipeline_id, lane };
        let Some(bitset_va) = ProbeManager::lane_address(&lock, backend, lane) else { return Err(Reason::ProbeFailed) };
        let build = builder();
        let work = move || {
            place.done(build(backend, bitset_va, PROBE_MAX_SLOT));
            drop(op);
        };
        if cfg!(test) {
            work();
            return lock().pair_probe_state(session_id, pipeline_id).unwrap_or(Err(Reason::ProbePending));
        }
        if let Err(err) = std::thread::Builder::new().name("vesuvite-mcap-probe".into()).spawn(work) {
            tracing::warn!(%err, pipeline_id, "pair capture: probe thread not started, its meshes cannot be recorded");
            return Err(Reason::ProbeFailed);
        }
        Err(Reason::ProbePending)
    }
}

fn probe_desc_builder(
    pipeline: &crate::pipeline::host::HostPipeline,
    compute: bool,
) -> impl FnOnce(&dyn HostBackend, u64, u32) -> Result<Option<ProbePipeline>, BackendError> + use<> {
    let (cs, graphics) = if compute { (pipeline.probe_compute_desc(), None) } else { (None, pipeline.probe_graphics_desc()) };
    move |backend, bitset_va, max_slot| {
        let compute = cs.map(|desc| backend.create_probe_compute_pipeline(&desc, bitset_va, max_slot));
        compute.or_else(|| graphics.map(|desc| backend.create_probe_graphics_pipeline(&desc, bitset_va, max_slot))).transpose()
    }
}

/// [`decide_heap_probe_on`], and for a draw with a pair ticket what the decision means to the pair.
pub(super) fn decide_probe<'a, B>(
    hub: &Arc<MicroCaptureHub>,
    backend: &'static dyn HostBackend,
    retire_pipeline: impl FnMut(PipelineId),
    mut req: ProbeBindRequest<'a>,
    stage_hashes: impl IntoIterator<Item = &'a str>,
    builder: impl Fn() -> B,
) -> HeapProbeBindDecision
where
    B: FnOnce(&dyn HostBackend, u64, u32) -> Result<Option<ProbePipeline>, BackendError> + Send + 'static,
{
    let ticket = super::active_pair_ticket(req.list_id, req.cmd);
    if let Some((op_token, ticket)) = &ticket {
        let session_id = super::ACTIVE_SESSION_ID.load(Ordering::Acquire);
        if let Err(why) = hub.ready_pair_probe(backend, session_id, req.pipeline_id, ticket.lane_side(), &builder) {
            pairs::fail(*op_token, why);
            return HeapProbeBindDecision::Skip;
        }
        req.variant = ticket.variant;
    }
    let decision = decide_heap_probe_on(hub, backend, retire_pipeline, req, stage_hashes, |b, va, max_slot| builder()(b, va, max_slot));
    let Some((op_token, ticket)) = ticket else { return decision };
    match decision {
        HeapProbeBindDecision::Skip => pairs::fail(op_token, Reason::ProbePending),
        // The slots were learned by an earlier draw of this mesh.
        HeapProbeBindDecision::RunVerifiedSnapshot { .. } if ticket.learn => {
            pairs::settle(op_token, Outcome::Learned);
            super::cancel_active_op_probe(op_token);
            return HeapProbeBindDecision::Skip;
        }
        HeapProbeBindDecision::RunProbe(_) if !ticket.learn => pairs::fail(op_token, Reason::ProbeFailed),
        _ => {}
    }
    decision
}

pub(crate) fn decide_heap_probe_for_bind(
    list_id: u64,
    cmd: CmdListHandle,
    pipeline: &crate::pipeline::host::HostPipeline,
    title_slot_limit: u32,
    compute: bool,
    empty_is_an_answer: bool,
) -> HeapProbeBindDecision {
    if pipeline.stages.is_empty() || pipeline.id.raw() == 0 {
        return HeapProbeBindDecision::Skip;
    }
    let Some(host) = super::super::host() else {
        return HeapProbeBindDecision::Skip;
    };
    decide_probe(
        &host.micro_capture,
        host.backend,
        |pid| host.retire_probe_pipeline_id(pid),
        ProbeBindRequest {
            list_id,
            cmd,
            pipeline_id: pipeline.id.raw(),
            pipeline_name: &pipeline.name,
            title_slot_limit,
            compute,
            variant: 0,
            empty_is_an_answer,
        },
        pipeline.stages.iter().map(|s| s.shader.hash.as_str()),
        || probe_desc_builder(pipeline, compute),
    )
}
