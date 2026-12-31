use super::HostModule;
use crate::v2::certify::{Roots, block_execs, live_values};
use crate::v2::ir::{HostOp, Op, Ty, ValueId};
use crate::v2::schedule::predicate_parts;

#[derive(Clone, Copy, Debug)]
pub(in crate::v2) struct HostLivenessOpts {
    pub skip_effect_edges: bool,
    pub include_lane_block_exec: bool,
    pub include_all_anchors: bool,
    pub follow_desc_high_twin: bool,
    pub respect_single_owner: bool,
    pub include_unlowered_predicate_masks: bool,
}

impl HostLivenessOpts {
    pub(in crate::v2) const EMIT: Self = Self {
        skip_effect_edges: true,
        include_lane_block_exec: true,
        include_all_anchors: false,
        follow_desc_high_twin: false,
        respect_single_owner: true,
        include_unlowered_predicate_masks: true,
    };

    pub(in crate::v2) const SEAL_MEM_META: Self = Self {
        skip_effect_edges: true,
        include_lane_block_exec: true,
        include_all_anchors: false,
        follow_desc_high_twin: false,
        respect_single_owner: true,
        include_unlowered_predicate_masks: true,
    };

    pub(in crate::v2) const DESC_VERIFY: Self = Self {
        skip_effect_edges: false,
        include_lane_block_exec: false,
        include_all_anchors: false,
        follow_desc_high_twin: true,
        respect_single_owner: true,
        include_unlowered_predicate_masks: false,
    };

    pub(in crate::v2) const LOWER_DESC: Self = Self {
        skip_effect_edges: false,
        include_lane_block_exec: false,
        include_all_anchors: true,
        follow_desc_high_twin: true,
        respect_single_owner: false,
        include_unlowered_predicate_masks: false,
    };
}

impl HostModule {
    pub(in crate::v2) fn entry_liveness(
        &self,
        opts: HostLivenessOpts,
        value_block: Option<&[u32]>,
    ) -> Vec<bool> {
        let m = &self.module;
        let mut roots = Roots::ENTRY.of(m);
        if opts.include_all_anchors {
            roots.extend(self.anchors());
        } else {
            roots.extend(self.lowered_serial_atomics.iter().map(|a| a.broadcast_old));
        }
        let paired = !self.half_origin.is_empty()
            && (!opts.respect_single_owner || !self.lowering_meta.single_owner_values);
        let computed_b_exec = if opts.include_lane_block_exec && value_block.is_none() {
            Some(block_execs(m))
        } else {
            None
        };
        live_values(m.values.len(), roots, |v, out| {
            let value = &m.values[v.index()];
            if opts.skip_effect_edges && matches!(value.op, Op::Host(HostOp::WorkgroupBarrier { .. })) {
                return;
            }
            if opts.include_lane_block_exec && matches!(value.op, Op::Lane(..)) {
                if let Some(vb) = value_block {
                    let b = vb[v.index()];
                    if b != u32::MAX {
                        out.push(m.blocks[b as usize].exec.0);
                    }
                } else if let Some(exec) = computed_b_exec.as_ref().and_then(|be| be[v.index()]) {
                    out.push(exec);
                }
            }
            let is_mem_or_io = matches!(value.op, Op::Mem(_) | Op::Io(_));
            if opts.skip_effect_edges && !opts.follow_desc_high_twin && !is_mem_or_io {
                return value.for_each_input(|u| {
                    if m.values[u.index()].ty != Ty::Effect {
                        out.push(u);
                    }
                });
            }
            let paired_effect = paired && is_mem_or_io && !self.is_lowered_serial_effect(v);
            let mut push = |u: ValueId| {
                out.push(u);
                if paired_effect {
                    let hi = self.high_of(u);
                    if hi != u {
                        out.push(hi);
                    }
                }
            };
            if opts.skip_effect_edges {
                let (after, lanes) = match &value.op {
                    Op::Mem(a) => (Some(a.after.0), Some(a.lanes.0)),
                    Op::Io(io) => (Some(io.after.0), Some(io.lanes.0)),
                    _ => (None, None),
                };
                let as_data = lanes.is_some_and(|l| {
                    let mut count = 0u8;
                    value.op.for_each_operand(|u| {
                        if u == l {
                            count = count.saturating_add(1);
                        }
                    });
                    count > 1
                });
                value.op.for_each_operand(|u| {
                    if Some(u) != after
                        && (Some(u) != lanes || as_data)
                        && m.values[u.index()].ty != Ty::Effect
                    {
                        push(u);
                    }
                });
                if !is_mem_or_io {
                    out.extend(value.guard.map(|g| g.0));
                } else if opts.include_unlowered_predicate_masks && !self.lowering_meta.predicates_lowered {
                    for mask in predicate_parts(m, v).0 {
                        push(mask);
                    }
                }
            } else {
                value.op.for_each_operand(&mut push);
                if let Some(g) = value.guard {
                    push(g.0);
                }
            }
            if opts.follow_desc_high_twin && paired && matches!(value.ty, Ty::Desc(_)) {
                let hi = self.high_of(v);
                if hi != v {
                    out.push(hi);
                }
            }
        })
    }

    pub(in crate::v2) fn for_each_inst_input(
        &self,
        id: ValueId,
        paired: bool,
        mut visit: impl FnMut(ValueId),
    ) {
        let v = &self.module.values[id.index()];
        let paired_effect = paired
            && !self.lowering_meta.single_owner_values
            && matches!(v.op, Op::Mem(_) | Op::Io(_))
            && !self.is_lowered_serial_effect(id);
        if !paired_effect {
            return v.for_each_input(visit);
        }
        for u in v.op.operands().chain(v.guard.map(|g| g.0)) {
            visit(u);
            let hi = self.high_of(u);
            if hi != u {
                visit(hi);
            }
        }
    }
}

/// Every value's inputs in one table, for passes that walk them more than once.
pub(in crate::v2) struct InputRows {
    start: Vec<u32>,
    items: Vec<ValueId>,
}

impl InputRows {
    /// Rows of what `read` visits for each of `values` ids.
    pub(in crate::v2) fn of(values: usize, mut read: impl FnMut(ValueId, &mut dyn FnMut(ValueId))) -> Self {
        let mut start = Vec::with_capacity(values + 1);
        start.push(0);
        let mut items = Vec::with_capacity(values * 3);
        for v in 0..values as u32 {
            read(ValueId(v), &mut |u| items.push(u));
            start.push(items.len() as u32);
        }
        Self { start, items }
    }

    /// `HostModule::for_each_inst_input` of every value but the phis, whose rows are empty.
    pub(in crate::v2) fn past_phis(host: &HostModule, paired: bool) -> Self {
        let m = &host.module;
        Self::of(m.values.len(), |v, push| {
            if !matches!(m.values[v.index()].op, Op::Phi(_) | Op::DescriptorPhi(_)) {
                host.for_each_inst_input(v, paired, push);
            }
        })
    }

    #[inline]
    pub(in crate::v2) fn row(&self, v: ValueId) -> &[ValueId] {
        &self.items[self.start[v.index()] as usize..self.start[v.index() + 1] as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HwStage;
    use crate::v2::cfg::{Block, BlockId, StructuredNode, Terminator};
    use crate::v2::contracts::WaveModel;
    use crate::v2::host::{HalfOrigin, HostLoweringMeta, HostMemMeta, SliceOwner};
    use crate::v2::ir::{
        Args, DescKind, DppCtrl, EffectId, ExecMask, ExportFormat, ExportTarget, FetchGate, FxMap,
        Interface, IoAccess, IoOp, LaneOp, Module, Value, Width,
    };

    fn host_with(model: WaveModel, values: Vec<Value>, half_origin: Vec<HalfOrigin>) -> HostModule {
        let instructions: Vec<ValueId> = (0..values.len() as u32).map(ValueId).collect();
        let (guest, width) = match model {
            WaveModel::LanePairs => (Width::W64, Width::W32),
            WaveModel::Native(w) => (w, w),
            _ => (Width::W64, Width::W32),
        };
        let module = Module {
            stage: HwStage::Cs,
            guest,
            entry: BlockId(0),
            blocks: vec![Block::new(ExecMask(ValueId(0)), instructions, Terminator::Return)],
            values,
            regions: vec![StructuredNode::Return(BlockId(0))],
            workgroup_size: Some([64, 1, 1]),
            lds_bytes: 0,
            private_words: 0,
            code_consts: None,
            interface: Interface::default(),
        };
        HostModule {
            module,
            width,
            model,
            physical: Some([64, 1, 1]),
            chunks: 1,
            converges: true,
            scratch: None,
            lowered_rendezvous: Vec::new(),
            lowered_rendezvous_loops: Vec::new(),
            half_origin,
            high_twin: FxMap::default(),
            lowered_serial_stores: Vec::new(),
            lowered_serial_atomics: Vec::new(),
            mem_meta: HostMemMeta::default(),
            lowering_meta: HostLoweringMeta::default(),
        }
    }

    #[test]
    fn entry_liveness_tracks_explicit_io_guard_slot_lane_fetch_and_paired_twins() {
        let values = vec![
            Value { offset: 0, ty: Ty::Mask, op: Op::EntryExec, guard: None },
            Value { offset: 0, ty: Ty::Effect, op: Op::EntryEffect, guard: None },
            Value { offset: 4, ty: Ty::BOOL, op: Op::Bits(1), guard: None },
            Value { offset: 8, ty: Ty::BOOL, op: Op::Bits(1), guard: None },
            Value { offset: 12, ty: Ty::U32, op: Op::Bits(0), guard: None },
            Value { offset: 16, ty: Ty::Mask, op: Op::Bits(3), guard: None },
            Value {
                offset: 20,
                ty: Ty::U32,
                op: Op::Host(HostOp::LaneFetch {
                    op: LaneOp::Dpp {
                        ctrl: DppCtrl::RowMirror,
                        row_mask: 0xf,
                        bank_mask: 0xf,
                        bound_ctrl: true,
                        fetch_inactive: false,
                    },
                    args: Args::new(&[ValueId(4), ValueId(4)]),
                    gate: FetchGate::exec(ValueId(5)),
                }),
                guard: None,
            },
            Value {
                offset: 24,
                ty: Ty::Effect,
                op: Op::Io(Box::new(IoAccess {
                    after: EffectId(ValueId(1)),
                    op: IoOp::Export {
                        target: ExportTarget::Pos(0),
                        format: ExportFormat::Full32,
                        data: vec![ValueId(6)],
                        channels: 1,
                        done: true,
                        valid_mask: false,
                        slot: Some(ValueId(4)),
                    },
                    lanes: ExecMask(ValueId(0)),
                    guard: Some(ValueId(2)),
                })),
                guard: None,
            },
            Value { offset: 28, ty: Ty::U32, op: Op::Bits(99), guard: None },
        ];
        let mut half_origin: Vec<HalfOrigin> = (0..values.len() as u32)
            .map(|i| HalfOrigin { guest: Some(ValueId(i)), owner: SliceOwner::Shared })
            .collect();
        half_origin[2] = HalfOrigin { guest: Some(ValueId(2)), owner: SliceOwner::Slice(0) };
        half_origin[3] = HalfOrigin { guest: Some(ValueId(2)), owner: SliceOwner::Slice(1) };

        let mut host = host_with(WaveModel::LanePairs, values, half_origin);
        host.high_twin.insert(ValueId(2), ValueId(3));
        host.lowering_meta.predicates_lowered = true;

        let live = host.entry_liveness(HostLivenessOpts::EMIT, None);
        assert!(live[2] && live[3], "paired io guard and high twin must be live");
        assert!(live[4] && live[5] && live[6], "export slot, lane fetch, and explicit FetchGate::Exec must be live");
        assert!(!live[8], "dead constant must stay dead");

        let mut inputs = Vec::new();
        host.for_each_inst_input(ValueId(7), true, |u| inputs.push(u));
        assert!(inputs.contains(&ValueId(2)) && inputs.contains(&ValueId(3)));
        assert!(inputs.contains(&ValueId(4)) && inputs.contains(&ValueId(6)));

        host.lowering_meta.single_owner_values = true;
        let single_live = host.entry_liveness(HostLivenessOpts::EMIT, None);
        assert!(single_live[2] && !single_live[3], "single_owner_values disables paired twin walk");
    }

    #[test]
    fn desc_verify_and_lower_desc_follow_desc_high_twin_respecting_single_owner() {
        let values = vec![
            Value { offset: 0, ty: Ty::Mask, op: Op::EntryExec, guard: None },
            Value { offset: 0, ty: Ty::Effect, op: Op::EntryEffect, guard: None },
            Value { offset: 4, ty: Ty::U32, op: Op::Bits(0), guard: None },
            Value { offset: 8, ty: Ty::Desc(DescKind::Buffer), op: Op::Host(HostOp::SlotDesc { slot: ValueId(2), kind: DescKind::Buffer }), guard: None },
            Value { offset: 12, ty: Ty::Desc(DescKind::Buffer), op: Op::Host(HostOp::SlotDesc { slot: ValueId(2), kind: DescKind::Buffer }), guard: None },
            Value {
                offset: 16,
                ty: Ty::Effect,
                op: Op::Mem(Box::new(crate::v2::ir::MemAccess {
                    after: EffectId(ValueId(1)),
                    op: crate::v2::ir::MemOp::Load,
                    space: crate::v2::ir::MemSpace::Buffer,
                    descriptor: Some(ValueId(3)),
                    sampler: None,
                    address: crate::v2::ir::Address::None,
                    data: Args::new(&[]),
                    result: Some(Ty::U32),
                    format: None,
                    dmask: 1,
                    flags: Default::default(),
                    lanes: ExecMask(ValueId(0)),
                    guard: None,
                    view: None,
                })),
                guard: None,
            },
        ];
        let mut half_origin: Vec<HalfOrigin> = (0..values.len() as u32)
            .map(|i| HalfOrigin { guest: Some(ValueId(i)), owner: SliceOwner::Shared })
            .collect();
        half_origin[3] = HalfOrigin { guest: Some(ValueId(3)), owner: SliceOwner::Slice(0) };
        half_origin[4] = HalfOrigin { guest: Some(ValueId(3)), owner: SliceOwner::Slice(1) };

        let mut host = host_with(WaveModel::LanePairs, values, half_origin);
        host.high_twin.insert(ValueId(3), ValueId(4));
        host.lowering_meta.single_owner_values = true;

        let desc_verify = host.entry_liveness(HostLivenessOpts::DESC_VERIFY, None);
        assert!(desc_verify[3] && !desc_verify[4]);
        let lower_desc = host.entry_liveness(HostLivenessOpts::LOWER_DESC, None);
        assert!(lower_desc[3] && lower_desc[4]);
    }

    #[test]
    fn value_guard_follows_high_twin_in_liveness_and_inst_inputs() {
        let values = vec![
            Value { offset: 0, ty: Ty::Mask, op: Op::EntryExec, guard: None },
            Value { offset: 0, ty: Ty::Effect, op: Op::EntryEffect, guard: None },
            Value { offset: 4, ty: Ty::Mask, op: Op::Bits(1), guard: None },
            Value { offset: 8, ty: Ty::Mask, op: Op::Bits(2), guard: None },
            Value {
                offset: 12,
                ty: Ty::Effect,
                op: Op::Mem(Box::new(crate::v2::ir::MemAccess {
                    after: EffectId(ValueId(1)),
                    op: crate::v2::ir::MemOp::Load,
                    space: crate::v2::ir::MemSpace::Lds,
                    descriptor: None,
                    sampler: None,
                    address: crate::v2::ir::Address::None,
                    data: Args::new(&[]),
                    result: Some(Ty::U32),
                    format: None,
                    dmask: 1,
                    flags: Default::default(),
                    lanes: ExecMask(ValueId(0)),
                    guard: None,
                    view: None,
                })),
                guard: Some(ExecMask(ValueId(2))),
            },
        ];
        let mut half_origin: Vec<HalfOrigin> = (0..values.len() as u32)
            .map(|i| HalfOrigin { guest: Some(ValueId(i)), owner: SliceOwner::Shared })
            .collect();
        half_origin[2] = HalfOrigin { guest: Some(ValueId(2)), owner: SliceOwner::Slice(0) };
        half_origin[3] = HalfOrigin { guest: Some(ValueId(2)), owner: SliceOwner::Slice(1) };

        let mut host = host_with(WaveModel::LanePairs, values, half_origin);
        host.high_twin.insert(ValueId(2), ValueId(3));

        let live = host.entry_liveness(HostLivenessOpts::DESC_VERIFY, None);
        assert!(live[2] && live[3], "v.guard and its high_twin must both be live");

        let mut inputs = Vec::new();
        host.for_each_inst_input(ValueId(4), true, |u| inputs.push(u));
        assert!(inputs.contains(&ValueId(2)) && inputs.contains(&ValueId(3)));
    }
}
