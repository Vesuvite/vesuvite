//! What a title list's packets do: one arm for each kind, in the order of the title's calls, on the thread that runs the list ([`super::settle`]). The bodies of the copies, clears, barriers and waits lie beside the methods that append them.

use super::*;
use crate::draw::State;
use crate::host::HostList;
use crate::packets::kinds as packet;
use crate::packets::{Packet, Packets, check};

/// This thread's name for what the title records, given back at the end of a run.
struct PhaseOfThread(Option<&'static str>);

impl PhaseOfThread {
    fn change(now: Option<&'static str>) -> Self {
        Self(crate::cardzones::title_records(now))
    }
}

impl Drop for PhaseOfThread {
    fn drop(&mut self) {
        crate::cardzones::title_records(self.0);
    }
}

thread_local! {
    static RUNNING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether this thread runs a list's packets now.
pub(crate) fn running() -> bool {
    RUNNING.get()
}

/// This thread runs packets while this lives.
struct Runs;

impl Runs {
    fn begin() -> Self {
        RUNNING.set(true);
        Self
    }
}

impl Drop for Runs {
    fn drop(&mut self) {
        RUNNING.set(false);
    }
}

/// Runs `packets` into `rec`, for `cause`.
pub(super) fn run(rec: &mut Recording, mut packets: Packets, cause: Cause) {
    let _runs = Runs::begin();
    let _phase = PhaseOfThread::change(rec.phase);
    let started = std::time::Instant::now();
    let checks = check::on();
    let mut calls = 0;
    while let Some(packet) = packets.next() {
        let kind = packet.kind();
        rec.tally.began(kind, rec.phase);
        if checks {
            calls += u64::from(!matches!(kind, crate::packets::Kind::Epoch | crate::packets::Kind::Phase));
            check::began(&packet, rec.epoch);
        }
        one(rec, packet);
        if checks {
            check::ended(kind, &rec.state);
        }
    }
    if checks {
        check::ran(cause, calls);
    }
    rec.tally.ran(started, cause);
}

#[inline]
fn one(rec: &mut Recording, packet: Packet<'_>) {
    match packet {
        Packet::Topology(&packet::Topology { topology }) => state(rec, |list, s| s.set_topology(list, topology)),
        // Through the draw state, which keeps them for the host list that continues this one after a cut (`State::replay`).
        Packet::Viewports { viewports } => state(rec, |list, s| s.set_viewports(list, viewports.unwrap_or(&[]))),
        Packet::Scissors { rects } => state(rec, |list, s| s.set_scissors(list, rects.unwrap_or(&[]))),
        Packet::BlendFactor(&packet::BlendFactor { factor }) => state(rec, |list, s| s.set_blend_factor(list, factor.as_ref())),
        Packet::StencilRef(&packet::StencilRef { reference }) => state(rec, |list, s| s.set_stencil_ref(list, reference)),
        Packet::DepthBounds(&packet::DepthBounds { min, max }) => state(rec, |list, s| s.set_depth_bounds(list, min, max)),
        Packet::QuadMask(&packet::QuadMask { mask }) => state(rec, |_, s| s.set_quad_mask(mask)),
        Packet::Pipeline(&packet::Pipeline { pipeline }) => {
            let _zone = vesuvite_tracy::zone_fine!("list: set pipeline");
            state(rec, |_, s| s.set_pipeline(pipeline));
        }
        Packet::Heaps { heaps } => state(rec, |_, s| s.set_heaps(heaps.unwrap_or(&[]))),
        Packet::Table { compute, slot, handle, note, writes } => {
            let _zone = vesuvite_tracy::zone_fine!("list: table");
            if let Some(writes) = writes {
                count_rewritten(handle, writes);
            }
            state(rec, |_, s| s.set_table(compute, slot, handle, note));
        }
        Packet::Constants { compute, slot, offset, values } => {
            let _zone = vesuvite_tracy::zone_fine!("list: constants");
            state(rec, |_, s| s.set_constants(compute, slot, values.unwrap_or(&[]), offset));
        }
        Packet::RootView(&packet::RootView { compute, slot, address, size }) => {
            let _zone = vesuvite_tracy::zone_fine!("list: root view");
            state(rec, |_, s| s.set_view(compute, slot, address, size));
        }
        Packet::IndexBuffer(&packet::IndexBuffer { view }) => {
            let _zone = vesuvite_tracy::zone_fine!("list: index buffer");
            state(rec, |_, s| s.set_index_buffer(view.as_ref()));
        }
        Packet::VertexBuffers { start, views } => {
            let _zone = vesuvite_tracy::zone_fine!("list: vertex buffers");
            state(rec, |_, s| s.set_vertex_buffers(start, views));
        }
        Packet::VertexBuffersCleared(&packet::VertexBuffersCleared { start, count }) => state(rec, |_, s| s.clear_vertex_buffers(start, count)),
        Packet::Targets { targets, depth } => {
            let _zone = vesuvite_tracy::zone_fine!("list: targets");
            let depth = depth.copied().unwrap_or_default();
            state(rec, |list, s| s.set_targets(list, targets.unwrap_or(&[]), depth));
        }
        Packet::Draw(&packet::Draw { vertices, instances, first, first_instance }) => {
            let _zone = vesuvite_tracy::zone_fine!("list: draw");
            state(rec, |list, s| s.draw(list, vertices, instances, first, first_instance));
        }
        Packet::DrawIndexed(&packet::DrawIndexed { indices, instances, first, base, first_instance }) => {
            let _zone = vesuvite_tracy::zone_fine!("list: draw");
            state(rec, |list, s| s.draw_indexed(list, indices, instances, first, base, first_instance));
        }
        Packet::Dispatch(&packet::Dispatch { x, y, z, threads }) => {
            let _zone = vesuvite_tracy::zone_fine!("list: dispatch");
            state(rec, |list, s| s.dispatch(list, x, y, z, threads));
        }
        Packet::DispatchMesh(&packet::DispatchMesh { x, y, z }) => {
            let _zone = vesuvite_tracy::zone_fine!("list: mesh dispatch");
            state(rec, |list, s| s.dispatch_mesh(list, x, y, z));
        }
        Packet::DispatchMeshIndirect(&packet::DispatchMeshIndirect { address }) => {
            let _zone = vesuvite_tracy::zone_fine!("list: mesh dispatch");
            state(rec, |list, s| {
                let ran = s.execute_indirect(list, state::MESH_X_INDIRECT, address, None);
                s.queried(list, ran);
                state::note_mesh_x_ran(ran);
            });
        }
        Packet::ExecuteIndirect(&indirect) => run_execute_indirect(rec, indirect),
        Packet::CopyBuffer(&copy) => run_copy_buffer(rec, copy),
        Packet::CopyTexture(&copy) => run_copy_texture(rec, copy),
        Packet::CopyResource(&copy) => run_copy_resource(rec, copy),
        Packet::CopyMemory(&copy) => run_copy_memory(rec, copy),
        Packet::Resolve(&resolve) => run_resolve(rec, resolve),
        Packet::ClearColor { target, color, rects } => run_clear_color(rec, target, color, rects.unwrap_or(&[])),
        Packet::ClearDepth { target, flags, depth, stencil, rects } => run_clear_depth(rec, target, flags, depth, stencil, rects.unwrap_or(&[])),
        Packet::Barriers { barriers } => run_barriers(rec, barriers.unwrap_or(&[])),
        Packet::BarrierGroups { count, groups } => run_barrier_groups(rec, count, groups),
        Packet::BeginQuery(&packet::BeginQuery { heap, kind, index }) => {
            if let Some(list) = rec.recording_list() {
                crate::query::begin(list, heap, kind, index);
            }
        }
        Packet::EndQuery(&packet::EndQuery { heap, kind, index }) => {
            if let Some(list) = rec.recording_list() {
                crate::query::end(list, heap, kind, index);
            }
        }
        Packet::ResolveQueries(&resolve) => run_resolve_queries(rec, resolve),
        Packet::WriteValue32(&write) => run_write32(rec, write),
        Packet::WriteValue64(&write) => run_write64(rec, write),
        Packet::WaitValue(&wait) => run_wait(rec, wait),
        Packet::SyncCache(&sync) => run_sync_cache(rec, sync),
        Packet::SyncWait(&sync) => run_sync_wait(rec, sync),
        Packet::Phase(&packet::Phase { name }) => {
            rec.phase = name;
            crate::cardzones::title_records(name);
        }
        Packet::Epoch(&packet::Epoch { number }) => rec.epoch = number,
        Packet::Fail(&packet::Fail { fault }) => {
            if let Some(list) = rec.recording_list() {
                list.fail(fault);
            }
        }
        Packet::Close(&packet::Close {}) => {
            if let Recording { host: Some(host), .. } = rec {
                host.close();
            }
        }
    }
}

/// `f` with the host list and draw state, if there is a host GPU.
#[inline]
fn state(rec: &mut Recording, f: impl FnOnce(&HostList, &mut State)) {
    let Recording { host: Some(host), state, .. } = rec else { return };
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    f(host, state);
    #[cfg(feature = "diagnostics")]
    crate::copystat::recorded(started);
}

/// Counts the persistent table at `handle` if it was written since its bind, after `writes` writes. No fault: a bind has the table's version of the title's bind (`crate::descriptor::cardrec::versions`).
fn count_rewritten(handle: u64, writes: u64) {
    if state::persistent_writes(handle) != Some(writes) {
        count::rewritten();
    }
}

/// `ExecuteIndirect`, resolved at the call: one draw, indexed draw, dispatch, mesh dispatch or single-pass dispatch (type 105, run as a plain dispatch) per record; signatures with root arguments are refused and counted per reason.
fn run_execute_indirect(rec: &mut Recording, indirect: packet::ExecuteIndirect) {
    let _zone = vesuvite_tracy::zone_fine!("list: ExecuteIndirect");
    let packet::ExecuteIndirect { signature, kind, stride, max, address, counted, counter } = indirect;
    let mut ran = false;
    let mut pipe_id = 0usize;
    let mut refusal = kind.err();
    if let (Ok(kind), Some(address)) = (kind, address)
        && (!counted || counter.is_some())
    {
        state(rec, |list, s| {
            pipe_id = s.current_pipeline();
            ran = s.execute_indirect(list, (kind, stride, max), address, counter);
            if kind != argument::DISPATCH {
                s.queried(list, ran);
            }
        });
        refusal = (!ran).then_some(IndirectRefusal::NotRun);
    } else if refusal.is_none() {
        refusal = Some(IndirectRefusal::Operands);
        #[cfg(feature = "diagnostics")]
        crate::pipeline::note_why(format!(
            "indirect signature {:?}: arguments in a buffer {}, count in a buffer {}",
            crate::signature::layout(signature),
            address.is_some(),
            !counted || counter.is_some()
        ));
    }
    let Some(refusal) = refusal else {
        return;
    };
    count_indirect_refused(refusal);
    static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&(signature as usize)) {
        seen.push(signature as usize);
        let pipeline = if pipe_id == 0 {
            "none"
        } else if crate::pipeline::is_skipped(pipe_id as This) {
            "skipped"
        } else if crate::pipeline::is_builder(pipe_id as This) {
            "builder"
        } else if let Some(p) = crate::pipeline::host_pipeline(pipe_id as This) {
            p.name.as_str()
        } else {
            "untranslated/missing"
        };
        tracing::warn!(
            stride,
            args = ?crate::signature::layout(signature).map(|(_, args)| args),
            max,
            address = ?address.map(|a| format!("{a:#x}")),
            counted,
            pipeline,
            why = refusal.name(),
            "indirect execution: dropped (said once per signature, counted per reason)"
        );
    }
}

/// Writes each query's result into the buffer once the list has run. Occlusion
/// counts (0) of an occlusion heap are the answers the host counted
/// (`crate::query`; on Linux copied on the card in the list's order), each as it is when this list has run: the lists that
/// counted them ran before it. Otherwise timestamps (type 2) are the GPU
/// clock then; occlusion counts of a heap the layer does not answer say a
/// million samples passed and binary occlusion (1) visible, so nothing is
/// culled by a query.
/// shortcut: timestamps, binary occlusion and pipeline statistics are not
/// run on the host GPU; their results are plausible values, not measured
/// ones (time spans come out as the submission's length). The title
/// resolves none of them.
fn run_resolve_queries(rec: &mut Recording, resolve: packet::ResolveQueries) {
    let _zone = vesuvite_tracy::zone_fine!("list: resolve queries");
    use crate::query::{BINARY_OCCLUSION as BINARY, OCCLUSION, PIPELINE_STATISTICS, TIMESTAMP};
    let packet::ResolveQueries { heap, kind, first, count, data, size, offset } = resolve;
    let data = data as *mut u8;
    let host = rec.recording_list();
    if kind == OCCLUSION {
        if offset.saturating_add(u64::from(count) * 8) > size {
            crate::query::resolve_refused();
            return;
        }
        let Some(list) = host else {
            crate::query::resolve_refused();
            return;
        };
        // SAFETY: inside the buffer, checked above.
        let dst = unsafe { data.add(offset as usize) } as u64;
        order::answers(list, dst, u64::from(count) * 8);
        if crate::query::resolve_on_card(list, heap, first, count, dst) {
            // The counts are summed by compute passes of ours in the title's list.
            rec.state.host_compute_lost();
            return;
        }
    }
    let (what, bytes) = match kind {
        OCCLUSION => (Written::Value(1 << 20), 8),
        BINARY => (Written::Value(1), 8),
        TIMESTAMP => (Written::GpuTimestamp, 8),
        PIPELINE_STATISTICS => (Written::Value(0), 88),
        _ => (Written::Value(0), 16),
    };
    if offset + u64::from(count) * bytes > size {
        crate::query::resolve_refused();
        return;
    }
    for i in 0..u64::from(count) {
        // Wider results are written as 8-byte pieces.
        for piece in 0..bytes / 8 {
            // SAFETY: inside the buffer, checked above.
            let at = unsafe { data.add((offset + i * bytes + piece * 8) as usize) };
            let what = if piece == 0 { what } else { Written::Value(0) };
            defer_write(host, at as u64, what, 8);
        }
    }
}

/// The title orders no shader write before a read with a sync (it
/// uses barriers). The cache action records nothing (the host's barriers
/// make memory visible).
fn run_sync_cache(rec: &Recording, sync: packet::SyncCache) {
    #[cfg(feature = "diagnostics")]
    if let Some(list) = rec.host_list() {
        crate::barriers::sync_seen(list, true, sync.flags, sync.control, "nothing recorded");
    }
    let _ = (rec, sync);
}

/// A global barrier ALL / COMMON to ALL / COMMON (`crate::barriers::sync_wait`).
fn run_sync_wait(rec: &Recording, sync: packet::SyncWait) {
    if let Some(list) = rec.host_list() {
        #[cfg(feature = "diagnostics")]
        crate::barriers::sync_seen(list, false, sync.flags, sync.control, "a global barrier ALL>ALL access COMMON>COMMON");
        crate::barriers::sync_wait(list);
        #[cfg(feature = "diagnostics")]
        crate::barriers::title_ordered_indirect(list);
    }
    let _ = sync;
}

#[cfg(test)]
#[path = "run_tests/mod.rs"]
mod tests;
