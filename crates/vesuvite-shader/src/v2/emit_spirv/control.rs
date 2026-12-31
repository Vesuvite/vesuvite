//! G: structured control flow, labels, phis, merges and guarded effect diamonds.
mod phis;

use super::super::births::Mark;
use super::super::cfg::{BlockId, StructuredNode, Terminator};
use super::super::host::SliceOwner;
use super::super::ir::{DescKind, HostOp, Module, Op, Ty, ValueId};
use super::super::schedule::{Action, GuardShape, RendezvousLoopShape, RendezvousShape, Step};
use super::types::{BARRIER_SEMANTICS, SCOPE_WORKGROUP, op};
use super::{Ctx, R, no, refuse_at};
use crate::HwStage;

/// A fence step: a barrier the schedule placed after a WAR or leader-broadcast load rather than an IR barrier.
fn war(m: &Module, step: &Step) -> bool {
    step.action == Action::Barrier && matches!(m.values[step.value.index()].op, Op::Mem(_))
}

/// The structured merge a header block declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Merge {
    Selection(BlockId),
    Loop { merge: BlockId, continuing: BlockId },
}

fn headers(nodes: &[StructuredNode], out: &mut [Option<Merge>]) {
    for node in nodes {
        match node {
            StructuredNode::If {
                header,
                yes,
                no,
                merge,
            } => {
                if let Some(slot) = out.get_mut(header.0) {
                    *slot = Some(Merge::Selection(*merge));
                }
                headers(yes, out);
                headers(no, out);
            }
            StructuredNode::Switch {
                header,
                arms,
                merge,
            } => {
                if let Some(slot) = out.get_mut(header.0) {
                    *slot = Some(Merge::Selection(*merge));
                }
                for a in arms {
                    headers(a, out);
                }
            }
            StructuredNode::Loop {
                header,
                body,
                exit,
                continuing,
                merge,
            } => {
                if let Some(slot) = out.get_mut(header.0) {
                    *slot = Some(Merge::Loop {
                        merge: *merge,
                        continuing: *continuing,
                    });
                }
                headers(body, out);
                headers(exit, out);
            }
            _ => {}
        }
    }
}

impl Ctx<'_> {
    pub fn label_of(&mut self, b: BlockId) -> u32 {
        let i = b.0;
        if self.labels.len() <= i {
            self.labels.resize(i + 1, 0);
        }
        let l = self.labels[i];
        if l != 0 {
            return l;
        }
        let l = self.s.id();
        self.labels[i] = l;
        l
    }

    fn set_tail(&mut self, b: BlockId, label: u32) {
        let i = b.0;
        if self.tails.len() <= i {
            self.tails.resize(i + 1, 0);
        }
        self.tails[i] = label;
    }

    fn record_lowered_rendezvous(&mut self) -> R<()> {
        let Some(ex) = self.plan.route().exchange.as_ref() else {
            return Ok(());
        };
        let host = self.plan.host();
        if ex.rendezvous.len() != host.lowered_rendezvous.len()
            || ex.rendezvous_loops.len() != host.lowered_rendezvous_loops.len()
        {
            return Err(no("unlowered rendezvous CFG in split exchange"));
        }
        let lowered_ifs = host.lowered_rendezvous.clone();
        let lowered_loops = host.lowered_rendezvous_loops.clone();
        for r in lowered_ifs {
            let after_yes = r.after_yes.map(|b| self.label_of(b));
            self.layout.rendezvous.push(RendezvousShape {
                header: r.header,
                yes_entry: r.yes_entry,
                no_entry: r.no_entry,
                merge: r.merge,
                after_yes,
                yes_blocks: r.yes_blocks,
                no_blocks: r.no_blocks,
            });
        }
        for rl in lowered_loops {
            self.layout.rendezvous_loops.push(RendezvousLoopShape {
                header: rl.header,
                continuing: rl.continuing,
                merge: rl.merge,
                blocks: rl.blocks,
                breaks: rl.breaks,
                merge_overrides: rl.merge_overrides,
            });
        }
        Ok(())
    }

    /// Emit every scheduled block in schedule order, then the unreachable merge targets.
    pub(super) fn walk(&mut self) -> R<()> {
        let nblocks = self.m.blocks.len();
        let mut merges = vec![None; nblocks];
        headers(&self.m.regions, &mut merges);
        let plan = self.plan;
        let sched_blocks = &plan.schedule().blocks;
        let mut emitted = vec![false; nblocks];
        let mut preds = vec![0usize; nblocks];
        for sb in sched_blocks {
            emitted[sb.block.0] = true;
            for e in self.m.blocks[sb.block.0].terminator.edges() {
                preds[e.to.0] += 1;
            }
        }
        if preds.get(self.m.entry.0).copied().unwrap_or(0) > 0 {
            return Err(no("entry block is a branch target"));
        }
        self.record_lowered_rendezvous()?;
        for (i, sb) in sched_blocks.iter().enumerate() {
            let b = sb.block;
            let label = self.label_of(b);
            if i == 0 {
                self.entry_label = label;
                self.f.label = label;
                self.pre.label = label;
                self.entry_prologue()?;
            } else {
                self.mark(Mark::Control);
                self.f.label(label);
            }
            self.layout.blocks.push((b, label));
            let merge = merges[b.0];
            self.block(b, i, merge, &emitted)?;
        }
        let mut pending: Vec<(BlockId, Option<BlockId>)> = Vec::new();
        for sb in sched_blocks {
            let h = sb.block;
            if let Some(m) = merges[h.0] {
                match m {
                    Merge::Selection(mg) => pending.push((mg, None)),
                    Merge::Loop { merge, continuing } => {
                        pending.push((merge, None));
                        pending.push((continuing, Some(h)));
                    }
                }
            }
        }
        pending.sort_by_key(|(b, _)| b.0);
        pending.dedup_by_key(|(b, _)| *b);
        for (b, back) in pending {
            if emitted.get(b.0).copied().unwrap_or(false) {
                continue;
            }
            let label = self.label_of(b);
            self.f.label(label);
            match back {
                Some(h) => {
                    let header = self.label_of(h);
                    self.f.raw(op::BRANCH, &[header]);
                }
                None => self.f.raw(op::UNREACHABLE, &[]),
            }
        }
        for (at, b) in std::mem::take(&mut self.phi_patches) {
            let tail = self.tails.get(b.0).copied().unwrap_or(0);
            if tail == 0 {
                return Err(no("phi predecessor was not emitted"));
            }
            self.f.words[at] = tail;
        }
        Ok(())
    }

    fn block(
        &mut self,
        b: BlockId,
        index: usize,
        merge: Option<Merge>,
        emitted: &[bool],
    ) -> R<()> {
        let header_label = self.f.label;
        let block = &self.m.blocks[b.0];
        let plan = self.plan;
        let steps = plan
            .schedule()
            .blocks
            .get(index)
            .map_or(&[][..], |s| s.steps.as_slice());
        let mut phi_end = 0;
        while phi_end < steps.len() {
            let step = steps[phi_end];
            if matches!(step.action, Action::Exchange { .. })
                || !matches!(self.value(step.value).op, Op::Phi(_) | Op::DescriptorPhi(_))
            {
                break;
            }
            self.mark(Mark::Value(step.value));
            self.with_slice(step.value, |c| c.phi(step, emitted))?;
            phi_end += 1;
        }
        let rest = &steps[phi_end..];
        if let Some(Merge::Loop { merge, continuing }) = merge
            && (!rest.is_empty() || continuing == b)
        {
            if self.f.label != header_label {
                return Err(no("loop merge emitted after CFG split in header block"));
            }
            self.mark(Mark::Control);
            let next = self.s.id();
            let m = self.label_of(merge);
            let c = if continuing == b {
                next
            } else {
                self.label_of(continuing)
            };
            self.f.raw(op::LOOP_MERGE, &[m, c, 0]);
            self.f.raw(op::BRANCH, &[next]);
            self.f.label(next);
            self.emit_rest(rest)?;
            self.set_tail(b, self.f.label);
            return self.terminator(header_label, None, &block.terminator);
        }
        self.emit_rest(rest)?;
        self.set_tail(b, self.f.label);
        self.terminator(header_label, merge, &block.terminator)
    }

    fn emit_rest(&mut self, rest: &[Step]) -> R<()> {
        for &s in rest {
            self.step(s)?;
        }
        Ok(())
    }

    fn terminator(&mut self, header_label: u32, merge: Option<Merge>, t: &Terminator) -> R<()> {
        self.mark(Mark::Control);
        let test = match t {
            Terminator::If { condition, .. } => Some(self.wave_value(*condition)?),
            _ => None,
        };
        let conditional = matches!(t, Terminator::If { .. } | Terminator::Switch { .. });
        match merge {
            Some(Merge::Selection(mg)) if conditional => {
                let m = self.label_of(mg);
                self.f.raw(op::SELECTION_MERGE, &[m, 0]);
            }
            Some(Merge::Loop { merge, continuing }) => {
                if self.f.label != header_label {
                    return Err(no("loop merge emitted after CFG split in header block"));
                }
                let (m, c) = (self.label_of(merge), self.label_of(continuing));
                self.f.raw(op::LOOP_MERGE, &[m, c, 0]);
            }
            _ => {}
        }
        match t {
            Terminator::Jump(e) | Terminator::Break(e) | Terminator::Continue(e) => {
                let to = self.label_of(e.to);
                self.f.raw(op::BRANCH, &[to]);
            }
            Terminator::If { yes, no, .. } => {
                let c = test.expect("an If's test");
                let (y, n) = (self.label_of(yes.to), self.label_of(no.to));
                self.f.raw(op::BRANCH_CONDITIONAL, &[c, y, n]);
            }
            Terminator::Switch {
                selector,
                default,
                cases,
            } => {
                let sel = self.wave_value(*selector)?;
                let mut a = vec![sel, self.label_of(default.to)];
                for (lit, e) in cases {
                    a.push(*lit);
                    a.push(self.label_of(e.to));
                }
                self.f.raw(op::SWITCH, &a);
            }
            Terminator::Return => {
                self.mesh_exit()?;
                self.f.raw(op::RETURN, &[]);
            }
        }
        Ok(())
    }

    /// Run `access` under the step's predicate in one selection; returns the merged result.
    pub fn guarded(
        &mut self,
        step: &Step,
        access: impl FnOnce(&mut Self) -> R<Option<(u32, u32)>>,
    ) -> R<Option<u32>> {
        let Some(pred) = self.predicate(step)? else {
            return Ok(access(self)?.map(|(_, id)| id));
        };
        let header = self.f.label;
        let (body, merge) = (self.s.id(), self.s.id());
        self.f.raw(op::SELECTION_MERGE, &[merge, 0]);
        self.f.raw(op::BRANCH_CONDITIONAL, &[pred, body, merge]);
        self.f.label(body);
        let prev_phi = self.mem.in_phi_merge;
        self.mem.in_phi_merge = true;
        let result = access(self);
        self.mem.in_phi_merge = prev_phi;
        let result = result?;
        let tail = self.f.label;
        self.f.raw(op::BRANCH, &[merge]);
        self.f.label(merge);
        self.layout.guards.push(GuardShape {
            step: *step,
            header,
            body,
            merge,
            predicate: pred,
        });
        Ok(match result {
            None => None,
            Some((ty, id)) => {
                let null = self.s.null(ty);
                let phi = self.o(op::PHI, ty, &[id, tail, null, header]);
                self.note_zero_when_false(phi, pred);
                Some(phi)
            }
        })
    }

    /// The workgroup barrier F certified right after load `step.value`: a WAR fence.
    fn war_barrier(&mut self, step: Step) -> R<()> {
        let at = self.value(step.value).offset;
        if !matches!(self.m.stage, HwStage::Cs | HwStage::Ms) {
            return Err(refuse_at(at, "workgroup barrier outside a compute entry"));
        }
        if !self.plan.execution().barriers.0.contains(&step.value) {
            return Err(refuse_at(at, "barrier outside the certified trace"));
        }
        let scope = self.uc(SCOPE_WORKGROUP);
        let sem = self.uc(BARRIER_SEMANTICS);
        self.f.raw(op::CONTROL_BARRIER, &[scope, scope, sem]);
        Ok(())
    }

    pub(super) fn slice_of(&self, v: ValueId) -> u8 {
        match self.plan.host().origin_of(v).map(|o| o.owner) {
            Some(SliceOwner::Slice(0)) => 1,
            Some(SliceOwner::Slice(_)) => 2,
            _ => 0,
        }
    }

    fn with_slice<T>(&mut self, v: ValueId, f: impl FnOnce(&mut Self) -> T) -> T {
        let slice = self.slice_of(v);
        let own_rounding = self.own_rounding.holds(v);
        let prev = [&self.f, &self.pre].map(|b| (b.slice, b.own_rounding));
        for b in [&mut self.f, &mut self.pre] {
            (b.slice, b.own_rounding) = (slice, own_rounding);
        }
        let out = f(self);
        for (b, prev) in [&mut self.f, &mut self.pre].into_iter().zip(prev) {
            (b.slice, b.own_rounding) = prev;
        }
        out
    }

    /// Emit one schedule step.
    fn step(&mut self, step: Step) -> R<()> {
        self.mark(Mark::Value(step.value));
        if let Action::Exchange { .. } = step.action {
            let Op::Host(HostOp::WorkgroupBarrier { slot, scope, semantics, .. }) = self.value(step.value).op else {
                return Err(refuse_at(self.offset(step.value), "exchange barrier without lowered host barrier"));
            };
            return self.host_barrier(step.value, slot, scope, semantics);
        }
        if war(self.m, &step) {
            return self.war_barrier(step);
        }
        self.with_slice(step.value, |c| c.step_value(step))
    }

    /// Emit one value or effect step.
    fn step_value(&mut self, step: Step) -> R<()> {
        let v = step.value;
        let value = self.value(v);
        match &value.op {
            Op::Mem(_) => self.mem_effect(step),
            Op::Io(_) => self.io_effect(step),
            Op::Host(HostOp::LeaderBroadcastStore { after, slot, value: src }) => {
                self.leader_broadcast_store(*after, *slot, *src)
            }
            Op::Host(HostOp::LoopReport { slot, offset, .. }) => {
                let (at, words) = super::super::contracts::loop_report_entry(self.report_hash, *offset);
                self.mem_loop_report(*slot, at, words);
                Ok(())
            }
            Op::Select { .. }
                if matches!(value.ty, Ty::Desc(DescKind::Sampler)) && self.m.immediate_sampler_words(v).is_some() =>
            {
                Ok(())
            }
            Op::Bitcast(_)
                if step.action == Action::Compute
                    && value.guard.is_none()
                    && !self.casts.bitcast_used.get(v.index()).copied().unwrap_or(true)
                    && self.vals.lookup(v).is_none() =>
            {
                Ok(())
            }
            _ if value.ty == Ty::Effect || !self.live[v.index()] => Ok(()),
            _ if self.vals.is_defined(v) => Ok(()),
            _ => self.compute(v),
        }
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod cap_tests;
#[cfg(test)]
mod counted_tests;
#[cfg(test)]
mod coalesce_tests;
