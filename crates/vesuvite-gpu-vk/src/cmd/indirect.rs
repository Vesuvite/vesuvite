use super::*;
use vesuvite_core::{FaultCounter, FaultKind, should_warn_pow2};

#[derive(Clone, Copy, Debug)]
enum IndirectRefused {
    ArgMissing,
    CountMissing,
    SigMissing,
}

impl IndirectRefused {
    const fn what(self) -> &'static str {
        match self {
            Self::ArgMissing => "argument buffer is not resident",
            Self::CountMissing => "count buffer is not resident",
            Self::SigMissing => "command signature is not registered",
        }
    }
}

static INDIRECT_REFUSED: [FaultCounter; 3] = [
    FaultCounter::new(FaultKind::Fault, "vk.draw", "indirect_arg_missing")
        .what("ExecuteIndirect whose argument buffer is not resident"),
    FaultCounter::new(FaultKind::Fault, "vk.draw", "indirect_count_missing")
        .what("counted ExecuteIndirect whose count buffer is not resident"),
    FaultCounter::new(FaultKind::Fault, "vk.draw", "indirect_sig_missing")
        .what("ExecuteIndirect whose command signature is not registered"),
];

fn note_indirect_refused(why: IndirectRefused, max_count: u32) -> u64 {
    let n = INDIRECT_REFUSED[why as usize].hit();
    if should_warn_pow2(n) {
        tracing::warn!(target: "vesuvite_gpu_vk::cmd", refused = n, max_count, "refused an ExecuteIndirect: {}; the command was not recorded", why.what());
    }
    n
}

const CLAMP_COUNTED_FLAG: u32 = 1;
const CLAMP_SPLIT_FLAG: u32 = 4;
const CLAMP_CHECK_FLAG: u32 = 8;
const CLAMP_SPLIT_PARTS_SHIFT: u32 = 16;
const CLAMP_MAX_SPLIT_PARTS: u32 = 16;
const CLAMP_MIN_SPLIT_SIZE: u32 = 65_535;
const CLAMP_MAX_SPLIT_SIZE: u32 = 1_048_576;
const CLAMP_DEFAULT_SPLIT_GROUPS: u32 = 276_480;
const DISPATCH_ARGS_BYTES: u64 = 12;

fn split_part_count(params: &IndirectClampParams) -> u32 {
    let split_size = params.count_offset.clamp(CLAMP_MIN_SPLIT_SIZE, CLAMP_MAX_SPLIT_SIZE);
    let encoded = params.has_count >> CLAMP_SPLIT_PARTS_SHIFT;
    let parts = if encoded == 0 {
        CLAMP_DEFAULT_SPLIT_GROUPS.div_ceil(split_size)
    } else {
        encoded
    };
    parts.clamp(1, CLAMP_MAX_SPLIT_PARTS)
}

fn split_args_ranges(params: &IndirectClampParams, dst_args_va: u64) -> Vec<std::ops::Range<u64>> {
    let unknown_records = params.has_count & (CLAMP_COUNTED_FLAG | CLAMP_CHECK_FLAG) != 0;
    if params.kind != 2 || params.has_count & CLAMP_SPLIT_FLAG == 0 || params.records == 0 || unknown_records {
        return Vec::new();
    }
    let record_bytes = u64::from(split_part_count(params)) * DISPATCH_ARGS_BYTES;
    let stride = u64::from(params.stride);
    let records = u64::from(params.records);
    let end_of = |record: u64| dst_args_va.saturating_add(record * stride + record_bytes);
    if stride <= record_bytes {
        return vec![dst_args_va..end_of(records - 1)];
    }
    (0..records)
        .map(|record| dst_args_va.saturating_add(record * stride)..end_of(record))
        .collect()
}

fn runs_direct(direct_enabled: bool, in_split_args: bool) -> bool {
    direct_enabled || in_split_args
}

impl CmdListSlot {
    pub(super) fn note_split_dispatch_args(&mut self, params: &IndirectClampParams, dst_args_va: u64) {
        self.split_dispatch_args.extend(split_args_ranges(params, dst_args_va));
    }

    fn reads_split_dispatch_args(&self, va: u64, bytes: u64) -> bool {
        let end = va.saturating_add(bytes);
        self.split_dispatch_args.iter().any(|r| r.start <= va && end <= r.end)
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_indirect_with<Live, Slot, Sig, Arg, Cnt>(
    max_count: u32,
    has_count: bool,
    try_live: impl FnOnce() -> Option<Live>,
    get_sig: impl FnOnce() -> Option<Sig>,
    get_arg: impl FnOnce() -> Option<Arg>,
    get_count: impl FnOnce() -> Result<Option<Cnt>, ()>,
    with_slot: impl FnOnce(&Live, &mut dyn FnMut(&mut Slot) -> bool) -> Option<bool>,
    mut in_slot: impl FnMut(&mut Slot, &Sig, &Arg, Option<&Cnt>) -> bool,
) -> bool {
    if max_count == 0 {
        return false;
    }
    let Some(alive) = try_live() else {
        return false;
    };
    crate::prof::note_execute_indirect(max_count, has_count);
    let Some(sig_info) = get_sig() else {
        note_indirect_refused(IndirectRefused::SigMissing, max_count);
        return false;
    };
    let Some(arg_entry) = get_arg() else {
        note_indirect_refused(IndirectRefused::ArgMissing, max_count);
        return false;
    };
    let count_vk = match get_count() {
        Ok(c) => c,
        Err(()) => {
            crate::prof::note_indirect_drop(crate::prof::IndirectDrop::CountMissing, max_count);
            note_indirect_refused(IndirectRefused::CountMissing, max_count);
            return false;
        }
    };
    let mut run = |slot: &mut Slot| in_slot(slot, &sig_info, &arg_entry, count_vk.as_ref());
    match with_slot(&alive, &mut run) {
        Some(recorded) => recorded,
        None => {
            note_no_list();
            false
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_indirect_in_slot_with<Slot, Src>(
    slot: &mut Slot,
    kind: IndirectKind,
    has_count: bool,
    max_count: u32,
    draw_source: impl FnOnce(&mut Slot) -> Option<Src>,
    begin_draw: impl FnOnce(&mut Slot) -> bool,
    ensure_index: impl FnOnce(&mut Slot) -> bool,
    end_rendering: impl FnOnce(&mut Slot),
    prepare_dispatch: impl FnOnce(&mut Slot) -> bool,
    dispatch_source: impl FnOnce(&mut Slot) -> Result<Src, ()>,
    has_mesh_ext: impl FnOnce() -> bool,
    emit: impl FnOnce(&mut Slot, IndirectKind, Src),
) -> bool {
    match kind {
        IndirectKind::Draw => {
            let Some(src) = draw_source(slot) else {
                return false;
            };
            if !begin_draw(slot) {
                return false;
            }
            emit(slot, kind, src);
            true
        }
        IndirectKind::DrawIndexed => {
            let Some(src) = draw_source(slot) else {
                return false;
            };
            if !begin_draw(slot) || !ensure_index(slot) {
                return false;
            }
            emit(slot, kind, src);
            true
        }
        IndirectKind::Dispatch => {
            end_rendering(slot);
            if !prepare_dispatch(slot) {
                return false;
            }
            let Ok(src) = dispatch_source(slot) else {
                if has_count {
                    crate::prof::note_indirect_drop(
                        crate::prof::IndirectDrop::CountedDispatch,
                        max_count,
                    );
                }
                return false;
            };
            emit(slot, kind, src);
            true
        }
        IndirectKind::DispatchMesh => {
            if !has_mesh_ext() {
                return false;
            }
            let Some(src) = draw_source(slot) else {
                return false;
            };
            if !begin_draw(slot) {
                return false;
            }
            emit(slot, kind, src);
            true
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_indirect_direct_with<Live, Slot, Sig, Arg>(
    max_count: u32,
    has_count: bool,
    try_live: impl FnOnce() -> Option<Live>,
    fallback: impl FnOnce() -> bool,
    get_sig: impl FnOnce() -> Option<Sig>,
    is_dispatch_sig: impl Fn(&Sig) -> bool,
    get_arg: impl FnOnce() -> Option<Arg>,
    runs_direct_for: impl FnOnce(&Live, &Sig, Option<&Arg>) -> bool,
    with_slot: impl FnOnce(&Live, &mut dyn FnMut(&mut Slot) -> bool) -> Option<bool>,
    end_rendering: impl FnOnce(&mut Slot),
    prepare_dispatch: impl FnOnce(&mut Slot) -> bool,
    emit: impl FnOnce(&mut Slot, &Sig, &Arg),
) -> bool {
    if max_count == 0 {
        return false;
    }
    if has_count {
        return fallback();
    }
    let Some(alive) = try_live() else {
        return false;
    };
    let Some(sig_info) = get_sig() else {
        note_indirect_refused(IndirectRefused::SigMissing, max_count);
        return false;
    };
    let arg_entry = get_arg();
    if !is_dispatch_sig(&sig_info) || !runs_direct_for(&alive, &sig_info, arg_entry.as_ref()) {
        drop(alive);
        return fallback();
    }
    crate::prof::note_execute_indirect(max_count, false);
    let Some(arg_entry) = arg_entry else {
        note_indirect_refused(IndirectRefused::ArgMissing, max_count);
        return false;
    };
    let mut end_rendering = Some(end_rendering);
    let mut prepare_dispatch = Some(prepare_dispatch);
    let mut emit = Some(emit);
    let mut run = |slot: &mut Slot| {
        (end_rendering.take().unwrap())(slot);
        if !(prepare_dispatch.take().unwrap())(slot) {
            return false;
        }
        (emit.take().unwrap())(slot, &sig_info, &arg_entry);
        true
    };
    match with_slot(&alive, &mut run) {
        Some(recorded) => recorded,
        None => {
            note_no_list();
            false
        }
    }
}

impl CmdManager {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_indirect_source(
        &self,
        slot: &mut CmdListSlot,
        clamp: Option<u32>,
        tap_kind: &'static str,
        stride: u64,
        max_count: u32,
        arg_entry: &crate::resource::VkBufferEntry,
        arg_offset: u64,
        count_buf: Option<(BufferId, u64)>,
    ) -> Option<(vk::Buffer, u64)> {
        if let Some(kind) = clamp {
            self.flush_lazy_barriers(slot, rendering::BarrierDomain::Indirect);
            return self
                .clamp_indirect_args(slot, kind, stride, max_count, arg_entry, arg_offset, count_buf)
                .ok();
        }
        self.flush_lazy_barriers(slot, rendering::BarrierDomain::Indirect);
        self.emit_indirect_tap(
            slot,
            tap_kind,
            arg_entry.buffer,
            arg_entry.gpu_va,
            arg_entry.vk_size,
            arg_offset,
            max_count,
            true,
        );
        Some((arg_entry.buffer, arg_offset))
    }

    pub fn cmd_execute_indirect(
        &self,
        cmd: CmdListHandle,
        sig: CmdSigHandle,
        max_count: u32,
        arg_buf: BufferId,
        arg_offset: u64,
        count_buf: Option<(BufferId, u64)>,
    ) {
        let _ = self.cmd_execute_indirect_checked(cmd, sig, max_count, arg_buf, arg_offset, count_buf);
    }

    pub fn cmd_execute_indirect_checked(
        &self,
        cmd: CmdListHandle,
        sig: CmdSigHandle,
        max_count: u32,
        arg_buf: BufferId,
        arg_offset: u64,
        count_buf: Option<(BufferId, u64)>,
    ) -> bool {
        self.execute_indirect(cmd, sig, max_count, arg_buf, arg_offset, count_buf).is_some()
    }

    /// What kind of call was recorded, by the signature it was recorded with; none if it was refused.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_indirect(
        &self,
        cmd: CmdListHandle,
        sig: CmdSigHandle,
        max_count: u32,
        arg_buf: BufferId,
        arg_offset: u64,
        count_buf: Option<(BufferId, u64)>,
    ) -> Option<IndirectKind> {
        let raw = &self.device.raw;
        let kind = std::cell::Cell::new(None);
        let recorded = execute_indirect_with(
            max_count,
            count_buf.is_some(),
            || self.device.try_live_read(),
            || self.pipelines.get_command_signature(sig).inspect(|sig| kind.set(Some(sig.kind))),
            || self.resources.get_buffer(arg_buf),
            || match count_buf {
                Some((b, off)) => match self.resources.get_buffer(b) {
                    Some(entry) => Ok(Some((entry.buffer, off))),
                    None => Err(()),
                },
                None => Ok(None),
            },
            |_alive, run| self.with_slot_mut_locked(cmd, |slot| run(slot)),
            |slot, sig_info, arg_entry, count_vk| {
                execute_indirect_in_slot_with(
                    slot,
                    sig_info.kind,
                    count_buf.is_some(),
                    max_count,
                    |slot| {
                        let (stride, clamp, tap_kind) = match sig_info.kind {
                            IndirectKind::Draw => (
                                u64::from(sig_info.byte_stride.max(16)),
                                ((clamp_indirect_mask() & CLAMP_BIT_DRAW) != 0).then_some(0),
                                "draw_indirect",
                            ),
                            IndirectKind::DrawIndexed => (
                                u64::from(sig_info.byte_stride.max(20)),
                                ((clamp_indirect_mask() & CLAMP_BIT_INDEXED) != 0).then_some(1),
                                "draw_indexed_indirect",
                            ),
                            IndirectKind::DispatchMesh => (
                                u64::from(sig_info.byte_stride.max(12)),
                                ((clamp_indirect_mask() & CLAMP_BIT_MESH) != 0).then_some(10),
                                "mesh_indirect",
                            ),
                            IndirectKind::Dispatch => unreachable!(),
                        };
                        let marker = self.emit_op_marker(slot, crate::diag::OpKind::ExecIndirect);
                        let (ind_buf, ind_off) = self.draw_indirect_source(
                            slot,
                            clamp,
                            tap_kind,
                            stride,
                            max_count,
                            arg_entry,
                            arg_offset,
                            count_buf,
                        )?;
                        Some((ind_buf, ind_off, stride, marker))
                    },
                    |slot| self.begin_draw(slot),
                    |slot| self.ensure_index_buffer_bound(slot),
                    |slot| self.end_rendering_slot(slot),
                    |slot| self.prepare_dispatch_sets(slot),
                    |slot| {
                        let stride = u64::from(sig_info.byte_stride.max(12));
                        let will_clamp = (clamp_indirect_mask() & CLAMP_BIT_DISPATCH) != 0
                            || count_buf.is_some();
                        self.flush_lazy_barriers(slot, rendering::BarrierDomain::Indirect);
                        self.emit_op_breadcrumb(
                            slot,
                            crate::diag::OpKind::ExecIndirect,
                            arg_entry.gpu_va,
                            arg_offset,
                            max_count,
                        );
                        self.emit_indirect_tap(
                            slot,
                            "dispatch_indirect",
                            arg_entry.buffer,
                            arg_entry.gpu_va,
                            arg_entry.vk_size,
                            arg_offset,
                            max_count,
                            true,
                        );
                        let (ind_buf, ind_off) = if will_clamp {
                            self.clamp_indirect_args(
                                slot,
                                2,
                                stride,
                                max_count,
                                arg_entry,
                                arg_offset,
                                count_buf,
                            )
                            .map_err(|_| ())?
                        } else {
                            (arg_entry.buffer, arg_offset)
                        };
                        Ok((ind_buf, ind_off, stride, 0))
                    },
                    || self.mesh_shader_ext().is_some(),
                    |slot, kind, (ind_buf, ind_off, stride, marker)| match kind {
                        IndirectKind::Draw => {
                            let ind_stride = stride as u32;
                            self.flush_gfx_push(slot);
                            crate::prof::inc_draws_ind();
                            slot.note_rp_draw();
                            self.record_op_bound(
                                slot,
                                marker,
                                crate::diag::OpKind::ExecIndirect,
                                arg_entry.gpu_va,
                                arg_offset,
                                max_count,
                            );
                            unsafe {
                                if let Some(&(cbuf, coff)) = count_vk {
                                    raw.cmd_draw_indirect_count(
                                        slot.buf.work(),
                                        ind_buf,
                                        ind_off,
                                        cbuf,
                                        coff,
                                        max_count,
                                        ind_stride,
                                    );
                                } else {
                                    raw.cmd_draw_indirect(
                                        slot.buf.work(), ind_buf, ind_off, max_count, ind_stride,
                                    );
                                }
                            }
                            slot.record_parity_use(false, true);
                        }
                        IndirectKind::DrawIndexed => {
                            let ind_stride = stride as u32;
                            self.flush_gfx_push(slot);
                            crate::prof::inc_draws_ind();
                            slot.note_rp_draw();
                            self.record_op_bound(
                                slot,
                                marker,
                                crate::diag::OpKind::ExecIndirect,
                                arg_entry.gpu_va,
                                arg_offset,
                                max_count,
                            );
                            unsafe {
                                if let Some(&(cbuf, coff)) = count_vk {
                                    raw.cmd_draw_indexed_indirect_count(
                                        slot.buf.work(),
                                        ind_buf,
                                        ind_off,
                                        cbuf,
                                        coff,
                                        max_count,
                                        ind_stride,
                                    );
                                } else {
                                    raw.cmd_draw_indexed_indirect(
                                        slot.buf.work(), ind_buf, ind_off, max_count, ind_stride,
                                    );
                                }
                            }
                            slot.record_parity_use(false, true);
                        }
                        IndirectKind::Dispatch => {
                            self.flush_compute_push(slot);
                            crate::prof::inc_dispatches_ind();
                            self.begin_work(slot, || CardWork::Dispatch);
                            let pso_raw = slot.bound_compute_handle.map_or(0, |p| p.index());
                            let q_start =
                                self.prof.begin_scope(slot.buf.work(), slot.queue, slot.rendering_active);
                            unsafe {
                                for i in 0..u64::from(max_count) {
                                    raw.cmd_dispatch_indirect(
                                        slot.buf.work(),
                                        ind_buf,
                                        ind_off + i * stride,
                                    );
                                }
                            }
                            slot.record_parity_use(true, true);
                            self.prof.end_scope(
                                slot.buf.work(),
                                slot.queue,
                                slot.rendering_active,
                                q_start,
                                StampKind::ComputeInd,
                                pso_raw,
                                max_count,
                            );
                        }
                        IndirectKind::DispatchMesh => {
                            if let Some(ext) = self.device.ext_mesh_shader.as_ref() {
                                let ind_stride = stride as u32;
                                self.flush_gfx_push(slot);
                                crate::prof::inc_mesh_ind();
                                slot.note_rp_draw();
                                self.record_op_bound(
                                    slot,
                                    marker,
                                    crate::diag::OpKind::ExecIndirect,
                                    arg_entry.gpu_va,
                                    arg_offset,
                                    max_count,
                                );
                                unsafe {
                                    if let Some(&(cbuf, coff)) = count_vk {
                                        ext.cmd_draw_mesh_tasks_indirect_count(
                                            slot.buf.work(),
                                            ind_buf,
                                            ind_off,
                                            cbuf,
                                            coff,
                                            max_count,
                                            ind_stride,
                                        );
                                    } else {
                                        ext.cmd_draw_mesh_tasks_indirect(
                                            slot.buf.work(), ind_buf, ind_off, max_count, ind_stride,
                                        );
                                    }
                                }
                                slot.record_parity_use(false, true);
                            }
                        }
                    },
                )
            },
        );
        kind.get().filter(|_| recorded)
    }

    pub fn cmd_execute_indirect_direct(
        &self,
        cmd: CmdListHandle,
        sig: CmdSigHandle,
        max_count: u32,
        arg_buf: BufferId,
        arg_offset: u64,
        count_buf: Option<(BufferId, u64)>,
    ) {
        let _ = self.cmd_execute_indirect_direct_checked(
            cmd, sig, max_count, arg_buf, arg_offset, count_buf,
        );
    }

    pub fn cmd_execute_indirect_direct_checked(
        &self,
        cmd: CmdListHandle,
        sig: CmdSigHandle,
        max_count: u32,
        arg_buf: BufferId,
        arg_offset: u64,
        count_buf: Option<(BufferId, u64)>,
    ) -> bool {
        self.execute_indirect_direct(cmd, sig, max_count, arg_buf, arg_offset, count_buf).is_some()
    }

    /// What kind of call was recorded, by the signature it was recorded with; none if it was refused.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_indirect_direct(
        &self,
        cmd: CmdListHandle,
        sig: CmdSigHandle,
        max_count: u32,
        arg_buf: BufferId,
        arg_offset: u64,
        count_buf: Option<(BufferId, u64)>,
    ) -> Option<IndirectKind> {
        let raw = &self.device.raw;
        let kind = std::cell::Cell::new(None);
        let recorded = execute_indirect_direct_with(
            max_count,
            count_buf.is_some(),
            || self.device.try_live_read(),
            || {
                kind.set(self.execute_indirect(cmd, sig, max_count, arg_buf, arg_offset, count_buf));
                kind.get().is_some()
            },
            || self.pipelines.get_command_signature(sig).inspect(|sig| kind.set(Some(sig.kind))),
            |sig_info| matches!(sig_info.kind, IndirectKind::Dispatch),
            || self.resources.get_buffer(arg_buf),
            |_alive, sig_info, arg_entry| {
                let stride = u64::from(sig_info.byte_stride.max(12));
                let split_args = !indirect_direct_enabled()
                    && arg_entry.is_some_and(|entry| {
                        let bytes = u64::from(max_count - 1) * stride + DISPATCH_ARGS_BYTES;
                        let va = entry.gpu_va.saturating_add(arg_offset);
                        self.with_slot_mut_locked(cmd, |slot| {
                            slot.reads_split_dispatch_args(va, bytes)
                        })
                        .unwrap_or(false)
                    });
                runs_direct(indirect_direct_enabled(), split_args)
            },
            |_alive, run| self.with_slot_mut_locked(cmd, |slot| run(slot)),
            |slot| self.end_rendering_slot(slot),
            |slot| self.prepare_dispatch_sets(slot),
            |slot, sig_info, arg_entry| {
                let stride = u64::from(sig_info.byte_stride.max(12));
                self.flush_lazy_barriers(slot, rendering::BarrierDomain::Indirect);
                self.emit_op_breadcrumb(
                    slot,
                    crate::diag::OpKind::IndirectDirect,
                    arg_entry.gpu_va,
                    arg_offset,
                    max_count,
                );
                self.emit_indirect_tap(
                    slot,
                    "dispatch_direct",
                    arg_entry.buffer,
                    arg_entry.gpu_va,
                    arg_entry.vk_size,
                    arg_offset,
                    max_count,
                    true,
                );
                self.flush_compute_push(slot);
                crate::prof::inc_dispatches_ind_direct();
                self.begin_work(slot, || CardWork::Dispatch);
                let pso_raw = slot.bound_compute_handle.map_or(0, |p| p.index());
                let q_start = self.prof.begin_scope(slot.buf.work(), slot.queue, slot.rendering_active);
                unsafe {
                    for i in 0..u64::from(max_count) {
                        raw.cmd_dispatch_indirect(
                            slot.buf.work(),
                            arg_entry.buffer,
                            arg_offset + i * stride,
                        );
                    }
                }
                slot.record_parity_use(true, true);
                self.prof.end_scope(
                    slot.buf.work(),
                    slot.queue,
                    slot.rendering_active,
                    q_start,
                    StampKind::ComputeIndDirect,
                    pso_raw,
                    max_count,
                );
            },
        );
        kind.get().filter(|_| recorded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slot() -> CmdListSlot {
        let bundle = RecycledCmdPool {
            pool: vk::CommandPool::null(),
            room: Default::default(),
            buf: vk::CommandBuffer::null(),
            dispatch_scratch: None,
            dispatch_budget: None,
            budget_back: None,
        };
        CmdListSlot::new(QueueKind::Graphics, bundle, true)
    }

    fn split_params(parts: u32, records: u32) -> IndirectClampParams {
        IndirectClampParams {
            kind: 2,
            stride: 12,
            records,
            args_offset: 0,
            has_count: CLAMP_SPLIT_FLAG | (parts << CLAMP_SPLIT_PARTS_SHIFT),
            count_offset: 65_535,
        }
    }

    fn covered_bytes(params: &IndirectClampParams) -> u64 {
        split_args_ranges(params, 0).iter().map(|r| r.end - r.start).sum()
    }

    #[test]
    fn only_a_dispatch_split_has_args_ranges() {
        assert_eq!(split_args_ranges(&split_params(4, 1), 0x100), vec![0x100..0x100 + 48]);
        assert_eq!(split_args_ranges(&split_params(99, 1), 0), vec![0..192]);
        assert_eq!(split_args_ranges(&split_params(4, 3), 0), vec![0..24 + 48]);
        assert!(split_args_ranges(&split_params(4, 0), 0).is_empty());
        let plain = IndirectClampParams { has_count: 0, ..split_params(4, 1) };
        assert!(split_args_ranges(&plain, 0).is_empty());
        let draw = IndirectClampParams { kind: 0, ..split_params(4, 1) };
        assert!(split_args_ranges(&draw, 0).is_empty());
    }

    #[test]
    fn zero_encoded_parts_follow_the_shader_part_count_of_the_split_size() {
        let params = split_params(0, 1);
        assert_eq!(params.count_offset, 65_535);
        assert_eq!(split_part_count(&params), 5);
        assert_eq!(covered_bytes(&params), 5 * DISPATCH_ARGS_BYTES);
        assert!(covered_bytes(&params) < 16 * DISPATCH_ARGS_BYTES);
        let mut s = slot();
        s.note_split_dispatch_args(&params, 0x1000);
        assert!(s.reads_split_dispatch_args(0x1000 + 4 * 12, 12), "fifth record is written");
        assert!(!s.reads_split_dispatch_args(0x1000 + 5 * 12, 12), "sixth record is not written");
        assert!(!s.reads_split_dispatch_args(0x1000, 16 * 12), "sixteen records are not covered");
    }

    #[test]
    fn split_part_count_matches_the_shader_for_every_size_and_encoding() {
        let at = |parts: u32, size: u32| IndirectClampParams { count_offset: size, ..split_params(parts, 1) };
        assert_eq!(split_part_count(&at(0, 0)), 5, "size clamps up to 65,535");
        assert_eq!(split_part_count(&at(0, 65_536)), 5);
        assert_eq!(split_part_count(&at(0, 100_000)), 3);
        assert_eq!(split_part_count(&at(0, 276_480)), 1);
        assert_eq!(split_part_count(&at(0, u32::MAX)), 1, "size clamps down to 1,048,576");
        assert_eq!(split_part_count(&at(7, 65_535)), 7);
        assert_eq!(split_part_count(&at(99, 65_535)), 16);
    }

    #[test]
    fn counted_or_checked_splits_cover_no_unwritten_records() {
        for flag in [CLAMP_COUNTED_FLAG, CLAMP_CHECK_FLAG] {
            let params = IndirectClampParams { has_count: split_params(2, 4).has_count | flag, ..split_params(2, 4) };
            assert!(split_args_ranges(&params, 0).is_empty(), "flag {flag}");
        }
    }

    #[test]
    fn strided_records_cover_only_the_bytes_each_one_writes() {
        let params = IndirectClampParams { stride: 64, ..split_params(2, 3) };
        assert_eq!(split_args_ranges(&params, 0x1000), vec![0x1000..0x1000 + 24, 0x1040..0x1040 + 24, 0x1080..0x1080 + 24]);
        let mut s = slot();
        s.note_split_dispatch_args(&params, 0x1000);
        assert!(s.reads_split_dispatch_args(0x1040 + 12, 12));
        assert!(!s.reads_split_dispatch_args(0x1000 + 24, 12), "gap between records is unwritten");
        assert!(!s.reads_split_dispatch_args(0x1000, 64 + 12), "read spanning a gap is not covered");
    }

    #[test]
    fn split_parts_run_direct_when_direct_dispatch_is_off_and_others_fall_back() {
        assert!(!parse_indirect_direct_env(Some("0")));
        let mut s = slot();
        s.note_split_dispatch_args(&split_params(3, 1), 0x1000);
        let part_in_split = s.reads_split_dispatch_args(0x1000 + 24, DISPATCH_ARGS_BYTES);
        assert!(part_in_split);
        assert!(runs_direct(false, part_in_split), "a split part never reaches the 65,535 clamp arm");
        let elsewhere = s.reads_split_dispatch_args(0x2000, DISPATCH_ARGS_BYTES);
        assert!(!elsewhere);
        assert!(!runs_direct(false, elsewhere), "a non-split dispatch honours VSV_INDIRECT_DIRECT=0");
        assert!(runs_direct(true, elsewhere));
    }

    #[test]
    fn split_range_covers_whole_records_only() {
        let mut s = slot();
        s.note_split_dispatch_args(&split_params(2, 1), 0x1000);
        assert!(s.reads_split_dispatch_args(0x1000, 12));
        assert!(s.reads_split_dispatch_args(0x1000 + 12, 12));
        assert!(!s.reads_split_dispatch_args(0x1000 + 16, 12), "straddles the end");
        assert!(!s.reads_split_dispatch_args(0x1000 - 4, 12), "starts before");
        assert!(!s.reads_split_dispatch_args(0x1000 + 24, 12), "just past the end");
    }

    #[test]
    fn refused_indirect_counts_x1_and_leaves_the_list_submittable() {
        use vesuvite_gpu_abi::{BufferId, CmdSigHandle, HostBackend, MemoryKind, MemoryPool};

        use crate::VulkanBackend;
        use crate::instance::WindowSurfaceDesc;

        let Some(backend) = crate::device_gate::require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
        let mgr = backend.cmd_manager();
        let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("create open graphics cmd list");
        let sig = backend.create_command_signature(IndirectKind::Dispatch, 12).expect("create signature");
        let arg = backend
            .create_buffer(MemoryKind::Card, MemoryPool::Copies, 4096, true, false)
            .expect("create argument buffer");
        let gone_sig = CmdSigHandle::from_parts(u32::MAX, u32::MAX);
        let gone_buf = BufferId::from_parts(u32::MAX, u32::MAX);
        let hits = |why: IndirectRefused| INDIRECT_REFUSED[why as usize].get();

        let before = hits(IndirectRefused::SigMissing);
        mgr.cmd_execute_indirect(cmd, gone_sig, 1, arg, 0, None);
        assert_eq!(hits(IndirectRefused::SigMissing), before + 1, "missing signature is counted");
        assert_eq!(backend.cmd_fault(cmd), None);

        let before = hits(IndirectRefused::ArgMissing);
        mgr.cmd_execute_indirect(cmd, sig, 1, gone_buf, 0, None);
        mgr.cmd_execute_indirect_direct(cmd, sig, 1, gone_buf, 0, None);
        assert_eq!(hits(IndirectRefused::ArgMissing), before + 2, "missing argument buffer is counted on both entry points");
        assert_eq!(backend.cmd_fault(cmd), None);

        let before = hits(IndirectRefused::CountMissing);
        mgr.cmd_execute_indirect(cmd, sig, 1, arg, 0, Some((gone_buf, 0)));
        assert_eq!(hits(IndirectRefused::CountMissing), before + 1, "missing count buffer is counted");
        assert_eq!(backend.cmd_fault(cmd), None, "a refused command never poisons the list");

        backend.close_cmd_list(cmd).expect("list stays closable and submittable");
        assert_eq!(backend.cmd_fault(cmd), None);
        backend.destroy_cmd_list(cmd);
        backend.destroy_buffer(arg);
    }

    #[test]
    fn split_ranges_reset_with_the_slot() {
        let mut s = slot();
        s.note_split_dispatch_args(&split_params(2, 1), 0x1000);
        assert!(s.reads_split_dispatch_args(0x1000, 12));
        s.reset_state();
        assert!(!s.reads_split_dispatch_args(0x1000, 12));
    }

    #[test]
    fn checked_indirect_returns_false_on_zero_count_non_live_missing_slot_and_missing_resources() {
        assert!(!execute_indirect_with::<(), CmdListSlot, IndirectKind, (), ()>(
            0,
            false,
            || panic!("zero max_count must not probe device liveness"),
            || unreachable!(),
            || unreachable!(),
            || unreachable!(),
            |_, _| unreachable!(),
            |_, _, _, _| unreachable!(),
        ));
        assert!(!execute_indirect_direct_with::<(), CmdListSlot, IndirectKind, ()>(
            0,
            false,
            || panic!("zero max_count must not probe device liveness"),
            || panic!("zero max_count must not invoke fallback"),
            || unreachable!(),
            |_| unreachable!(),
            || unreachable!(),
            |_, _, _| unreachable!(),
            |_, _| unreachable!(),
            |_| unreachable!(),
            |_| unreachable!(),
            |_, _, _| unreachable!(),
        ));
        assert!(!execute_indirect_with::<(), CmdListSlot, IndirectKind, (), ()>(
            1,
            false,
            || None,
            || panic!("non-live device must not look up signature"),
            || unreachable!(),
            || unreachable!(),
            |_, _| panic!("non-live device must not lock cmd slot"),
            |_, _, _, _| unreachable!(),
        ));
        assert!(!execute_indirect_direct_with::<(), CmdListSlot, IndirectKind, ()>(
            1,
            false,
            || None,
            || unreachable!(),
            || panic!("non-live device must not look up signature"),
            |_| unreachable!(),
            || unreachable!(),
            |_, _, _| unreachable!(),
            |_, _| panic!("non-live device must not lock cmd slot"),
            |_| unreachable!(),
            |_| unreachable!(),
            |_, _, _| unreachable!(),
        ));

        let sig_before = INDIRECT_REFUSED[IndirectRefused::SigMissing as usize].get();
        assert!(!execute_indirect_with::<(), CmdListSlot, IndirectKind, (), ()>(
            1,
            false,
            || Some(()),
            || None,
            || unreachable!(),
            || unreachable!(),
            |_, _| unreachable!(),
            |_, _, _, _| unreachable!(),
        ));
        assert!(!execute_indirect_direct_with::<(), CmdListSlot, IndirectKind, ()>(
            1,
            false,
            || Some(()),
            || unreachable!(),
            || None,
            |_| true,
            || unreachable!(),
            |_, _, _| unreachable!(),
            |_, _| unreachable!(),
            |_| unreachable!(),
            |_| unreachable!(),
            |_, _, _| unreachable!(),
        ));
        assert!(INDIRECT_REFUSED[IndirectRefused::SigMissing as usize].get() >= sig_before + 2);

        let arg_before = INDIRECT_REFUSED[IndirectRefused::ArgMissing as usize].get();
        assert!(!execute_indirect_with::<(), CmdListSlot, IndirectKind, (), ()>(
            1,
            false,
            || Some(()),
            || Some(IndirectKind::Dispatch),
            || None,
            || unreachable!(),
            |_, _| unreachable!(),
            |_, _, _, _| unreachable!(),
        ));
        assert!(!execute_indirect_direct_with::<(), CmdListSlot, IndirectKind, ()>(
            1,
            false,
            || Some(()),
            || unreachable!(),
            || Some(IndirectKind::Dispatch),
            |k| matches!(k, IndirectKind::Dispatch),
            || None,
            |_, _, _| true,
            |_, _| unreachable!(),
            |_| unreachable!(),
            |_| unreachable!(),
            |_, _, _| unreachable!(),
        ));
        assert!(INDIRECT_REFUSED[IndirectRefused::ArgMissing as usize].get() >= arg_before + 2);

        let cnt_before = INDIRECT_REFUSED[IndirectRefused::CountMissing as usize].get();
        assert!(!execute_indirect_with::<(), CmdListSlot, IndirectKind, (), ()>(
            1,
            true,
            || Some(()),
            || Some(IndirectKind::Draw),
            || Some(()),
            || Err(()),
            |_, _| unreachable!(),
            |_, _, _, _| unreachable!(),
        ));
        assert!(INDIRECT_REFUSED[IndirectRefused::CountMissing as usize].get() >= cnt_before + 1);

        assert!(!execute_indirect_with::<(), CmdListSlot, IndirectKind, (), ()>(
            1,
            false,
            || Some(()),
            || Some(IndirectKind::Dispatch),
            || Some(()),
            || Ok(None),
            |_, _| None,
            |_, _, _, _| unreachable!(),
        ));
        assert!(!execute_indirect_direct_with::<(), CmdListSlot, IndirectKind, ()>(
            1,
            false,
            || Some(()),
            || unreachable!(),
            || Some(IndirectKind::Dispatch),
            |k| matches!(k, IndirectKind::Dispatch),
            || Some(()),
            |_, _, _| true,
            |_, _| None,
            |_| unreachable!(),
            |_| unreachable!(),
            |_, _, _| unreachable!(),
        ));
    }

    #[test]
    fn checked_indirect_propagates_every_slot_emission_refusal_and_accepts_only_recorded_ops() {
        let mut s = slot();
        let mut emitted = 0u32;

        assert!(!execute_indirect_in_slot_with(
            &mut s,
            IndirectKind::Draw,
            false,
            1,
            |_| None::<u32>,
            |_| unreachable!(),
            |_| unreachable!(),
            |_| unreachable!(),
            |_| unreachable!(),
            |_| unreachable!(),
            || unreachable!(),
            |_, _, _| emitted += 1,
        ));
        assert!(!execute_indirect_in_slot_with(
            &mut s,
            IndirectKind::Draw,
            false,
            1,
            |_| Some(1u32),
            |_| false,
            |_| unreachable!(),
            |_| unreachable!(),
            |_| unreachable!(),
            |_| unreachable!(),
            || unreachable!(),
            |_, _, _| emitted += 1,
        ));
        assert!(!execute_indirect_in_slot_with(
            &mut s,
            IndirectKind::DrawIndexed,
            false,
            1,
            |_| Some(1u32),
            |_| true,
            |_| false,
            |_| unreachable!(),
            |_| unreachable!(),
            |_| unreachable!(),
            || unreachable!(),
            |_, _, _| emitted += 1,
        ));
        assert!(!execute_indirect_in_slot_with(
            &mut s,
            IndirectKind::Dispatch,
            false,
            1,
            |_| unreachable!(),
            |_| unreachable!(),
            |_| unreachable!(),
            |_| {},
            |_| false,
            |_| unreachable!(),
            || unreachable!(),
            |_, _, _: u32| emitted += 1,
        ));
        assert!(!execute_indirect_in_slot_with(
            &mut s,
            IndirectKind::Dispatch,
            true,
            1,
            |_| unreachable!(),
            |_| unreachable!(),
            |_| unreachable!(),
            |_| {},
            |_| true,
            |_| Err::<u32, ()>(()),
            || unreachable!(),
            |_, _, _| emitted += 1,
        ));
        assert!(!execute_indirect_in_slot_with(
            &mut s,
            IndirectKind::DispatchMesh,
            false,
            1,
            |_| unreachable!(),
            |_| unreachable!(),
            |_| unreachable!(),
            |_| unreachable!(),
            |_| unreachable!(),
            |_| unreachable!(),
            || false,
            |_, _, _: u32| emitted += 1,
        ));
        assert!(!execute_indirect_in_slot_with(
            &mut s,
            IndirectKind::DispatchMesh,
            false,
            1,
            |_| Some(1u32),
            |_| false,
            |_| unreachable!(),
            |_| unreachable!(),
            |_| unreachable!(),
            |_| unreachable!(),
            || true,
            |_, _, _| emitted += 1,
        ));
        assert_eq!(emitted, 0, "refused indirect commands must never emit");

        for kind in [
            IndirectKind::Draw,
            IndirectKind::DrawIndexed,
            IndirectKind::Dispatch,
            IndirectKind::DispatchMesh,
        ] {
            assert!(execute_indirect_in_slot_with(
                &mut s,
                kind,
                false,
                1,
                |_| Some(1u32),
                |_| true,
                |_| true,
                |_| {},
                |_| true,
                |_| Ok(1u32),
                || true,
                |_, _, _| emitted += 1,
            ));
        }
        assert_eq!(emitted, 4);

        let mut direct_emitted = 0u32;
        assert!(!execute_indirect_direct_with::<(), CmdListSlot, IndirectKind, ()>(
            1,
            false,
            || Some(()),
            || unreachable!(),
            || Some(IndirectKind::Dispatch),
            |k| matches!(k, IndirectKind::Dispatch),
            || Some(()),
            |_, _, _| true,
            |_, run| Some(run(&mut s)),
            |_| {},
            |_| false,
            |_, _, _| direct_emitted += 1,
        ));
        assert_eq!(direct_emitted, 0);
        assert!(execute_indirect_direct_with::<(), CmdListSlot, IndirectKind, ()>(
            1,
            false,
            || Some(()),
            || unreachable!(),
            || Some(IndirectKind::Dispatch),
            |k| matches!(k, IndirectKind::Dispatch),
            || Some(()),
            |_, _, _| true,
            |_, run| Some(run(&mut s)),
            |_| {},
            |_| true,
            |_, _, _| direct_emitted += 1,
        ));
        assert_eq!(direct_emitted, 1);

        let mut fallback_ran = false;
        assert!(!execute_indirect_direct_with::<(), CmdListSlot, IndirectKind, ()>(
            1,
            true,
            || unreachable!(),
            || {
                fallback_ran = true;
                false
            },
            || unreachable!(),
            |_| unreachable!(),
            || unreachable!(),
            |_, _, _| unreachable!(),
            |_, _| unreachable!(),
            |_| unreachable!(),
            |_| unreachable!(),
            |_, _, _| unreachable!(),
        ));
        assert!(fallback_ran, "counted indirect delegates to fallback and returns its bool");
    }
}
