use super::predicates::{is_branchless_d3, lowered_guard, predicate_parts};
use super::trace::EmissionTrace;
use super::trace_effects::written_pointer;
use super::trace_lds::{LdsInitPhase, Quad};
use super::trace_tables::{
    Diamond, Frame, OUTPUT, PHI, Progress, SUBGROUP, Seen, WORKGROUP, terminator, writes,
};
use super::{Action, BITWISE_OR, GuardShape, Reach, Step, TraceRule};
use crate::HwStage;
use crate::v2::cfg::Terminator;
use crate::v2::ir::{HostOp, HostScope, MemSpace, Op};
use crate::v2::wave::barriers::is_barrier;

impl<'a> EmissionTrace<'a> {
    /// Entry labels: the entry block's, each scheduled block's in order, internal labels a branch already named,
    /// or trailing unreachable merge targets.
    pub(super) fn label(&mut self, id: u32) -> bool {
        if self.expect_label.take().is_some_and(|expected| expected != id) {
            return false;
        }
        self.current = id;
        let layout = self.blocks.get(&id).copied();
        if layout.is_some() {
            self.nested.clear();
        } else if let Some(at) = self.nested.iter().rposition(|&m| m == id) {
            self.nested.truncate(at);
        }
        if self.open.as_ref().is_some_and(|d| d.claim.merge == id) {
            let d = self.open.take().expect("open diamond");
            let step = self.steps[d.step];
            let write = writes(&self.module.values[step.value.index()].op);
            if layout.is_some()
                || (d.writes > 0) != write
                || d.binding.as_ref().is_some_and(|b| !b.complete())
            {
                return false;
            }
        }
        if self.next_block == 0 {
            let entry = self.order[0];
            if layout.is_some_and(|b| b != entry) || *self.labels.entry(entry).or_insert(id) != id {
                return false;
            }
            self.blocks.insert(id, entry);
            self.segment = Some(entry);
            self.next_block = 1;
            return true;
        }
        if let Some(b) = layout {
            if self.extra
                || self.open.is_some()
                || self.order.get(self.next_block) != Some(&b)
                || !self.close_segment()
            {
                return false;
            }
            self.segment = Some(b);
            self.next_block += 1;
            return true;
        }
        if self.targeted.contains(&id) && !self.extra {
            return self.segment.is_some();
        }
        if !self.merges.contains(&id) || self.open.is_some() || !self.close_segment() {
            return false;
        }
        self.extra = true;
        self.next_block == self.order.len()
    }

    /// The last terminator under a block's labels is its IR terminator, edge for edge.
    pub(super) fn close_segment(&mut self) -> bool {
        self.check(TraceRule::Segment, Self::segment_closes)
    }

    pub(super) fn segment_closes(&mut self) -> bool {
        let Some(b) = self.segment.take() else {
            return true;
        };
        let Some(t) = self.last_term.take() else {
            return false;
        };
        let label = |e: &crate::v2::cfg::Edge| self.labels.get(&e.to).copied();
        match (&self.module.blocks[b.0].terminator, t[0] as u16, &t[1..]) {
            (Terminator::Jump(e) | Terminator::Break(e) | Terminator::Continue(e), 249, [to]) => {
                label(e) == Some(*to)
            }
            (Terminator::If { yes, no, .. }, 250, &[c, y, n, ..]) => {
                let closes = label(yes) == Some(y) && label(no) == Some(n);
                if closes && (self.lowers_serials() || self.has_lowered_mesh_exports) {
                    self.ir_branches.insert(b, [c, y, n]);
                }
                closes
            }
            (Terminator::Switch { default, cases, .. }, 251, [_, d, rest @ ..]) => {
                label(default) == Some(*d)
                    && rest.len() == cases.len() * 2
                    && cases
                        .iter()
                        .zip(rest.chunks(2))
                        .all(|((lit, e), pair)| pair[0] == *lit && label(e) == Some(pair[1]))
            }
            (Terminator::Return, 253, []) => true,
            _ => false,
        }
    }

    /// Consume the ungated steps before `to`: none may need a guard or be a barrier, every paired access
    /// was bound, and visible writes appeared iff one of them writes.
    pub(super) fn advance(&mut self, to: usize) -> bool {
        self.check(TraceRule::StepOrder, |t| t.advances(to))
    }

    pub(super) fn advances(&mut self, to: usize) -> bool {
        if to < self.cursor || to > self.steps.len() || self.loose.is_some() {
            return false;
        }
        let mut writer = false;
        for i in self.cursor..to {
            let step = self.steps[i];
            if matches!(step.action, Action::Barrier | Action::Exchange { .. }) || self.needs_guard(&step) {
                return false;
            }
            if self.paired_access(&step) && !self.ungated.remove(&i) {
                return false;
            }
            writer |= writes(&self.module.values[step.value.index()].op);
        }
        let ok = writer == (self.window > 0);
        self.window = 0;
        self.cursor = to;
        ok
    }

    pub(super) fn needs_guard(&self, step: &Step) -> bool {
        if !self.paired_access(step)
            && is_branchless_d3(self.module, self.robust_ssbo_loads, &self.branchless_d3, step)
        {
            return false;
        }
        if self.predicates_lowered {
            let v = &self.module.values[step.value.index()];
            return match &v.op {
                Op::Mem(a) => {
                    if self.already_guarded.contains(&step.value) {
                        false
                    } else {
                        a.guard.and_then(|g| lowered_guard(self.module, g)).is_some()
                    }
                }
                Op::Io(io) => {
                    if self.is_lowered_mesh_export(step.value) {
                        false
                    } else {
                        io.guard.and_then(|g| lowered_guard(self.module, g)).is_some()
                    }
                }
                _ => false,
            };
        }
        let (masks, guard) = predicate_parts(self.module, step.value);
        !masks.is_empty() || guard.is_some()
    }

    pub(super) fn find(&self, step: &Step) -> Option<usize> {
        self.step_index.find_from(step, self.cursor)
    }

    pub(super) fn entry_instruction(&mut self, inst: &'a [u32]) -> bool {
        let op = inst[0] as u16;
        let args = &inst[1..];
        if self.extra {
            return match (op, args) {
                (249, [to]) => self.blocks.contains_key(to),
                (255, []) => true,
                _ => false,
            };
        }
        if terminator(op) {
            self.last_term = Some(inst);
        }
        let paired = self.pairs.is_some();
        self.invocation_index(op, args);
        if let (BITWISE_OR, [_, _, a, b]) = (op, args)
            && self.unread_vote.is_some_and(|v| v == *a || v == *b)
        {
            self.unread_vote = None;
        }
        if self.scratch.is_some() {
            self.elected_publish(op, args);
        }
        if self.scratch.is_some() || self.exchange_vote.is_some() {
            if let (246 | 247, [merge, ..]) = (op, args)
                && !self.blocks.contains_key(merge)
            {
                self.nested.push(*merge);
            }
        }
        match (op, args) {
            (59, _) if self.exchange_slot.is_some_and(|var| args.get(1) == Some(&var)) => {
                return self.check(TraceRule::Exchange, |t| t.slot_declaration(args));
            }
            (61, [_, id, pointer, ..]) if self.exchange_slot == Some(*pointer) => {
                self.ping_pong.slot_loaded(*id);
            }
            (62, [pointer, value, ..]) if self.exchange_slot == Some(*pointer) => {
                return self.check(TraceRule::Exchange, |t| t.slot_toggle(*value));
            }
            (PHI, [_, id, ..]) if paired => {
                self.phi_blocks.insert(*id, self.current);
            }
            (246, [merge, cont, ..]) if paired => {
                self.loop_merges.insert(self.current, (*merge, *cont));
            }
            (250, [c, t, f, ..]) if paired => {
                self.conditions.insert(self.current, [*c, *t, *f]);
            }
            _ => {}
        }
        if self.module.stage == HwStage::Ps
            && !self.frag_coord.is_empty()
            && let [_, id, rest @ ..] = args
        {
            let keep = match (op, rest) {
                (61, [var, ..]) => self.frag_coord.contains(var),
                (81, [fc, idx]) => *idx <= 1 && self.insts.contains_key(fc),
                (109, [c]) => self.insts.contains_key(c),
                (199, [x, _]) => self.insts.contains_key(x),
                (196, [py, _]) => self.insts.contains_key(py),
                (197, [px, py]) => self.insts.contains_key(px) && self.insts.contains_key(py),
                (194, [_, bit]) => self.insts.contains_key(bit),
                (170, [keep, _]) => self.insts.contains_key(keep),
                _ => false,
            };
            if keep {
                self.insts.insert(*id, (op, rest));
            }
        }
        match self.quad {
            Some(q) if q != Quad::Done => return self.check(TraceRule::QuadPrologue, |t| t.quad_prologue(q, op, args)),
            _ if op == 250 && args.first().is_some_and(|&c| self.quad_test(c)) => return self.check(TraceRule::QuadPrologue, |_| false),
            _ => {}
        }
        if self.lds_init.as_ref().is_some_and(|l| l.phase != LdsInitPhase::Done) {
            return self.check(TraceRule::LdsZeroInit, |t| t.lds_init_step(op, args));
        }
        match self.frame {
            Some(Frame::Entry { counts }) => return self.check(TraceRule::MeshFrame, |t| t.frame_entry(op, args, counts)),
            Some(Frame::Alone { allocated, stores, guarded }) => {
                return self.check(TraceRule::MeshFrame, |t| t.frame_alone(op, args, allocated, stores, guarded));
            }
            Some(Frame::Exit) => return self.check(TraceRule::MeshFrame, |t| t.frame_exit(op, args)),
            Some(Frame::Body | Frame::Done) if op == 5295 => return self.check(TraceRule::MeshFrame, |_| false),
            _ => {}
        }
        if let Some(claim) = self.pending.take() {
            return self.check(TraceRule::GuardDiamond, |t| {
                op == 250 && args.get(..3) == Some(&[claim.predicate, claim.body, claim.merge][..]) && t.open_diamond(claim)
            });
        }
        if op == 61 && let [_, _, p, ..] = args && self.thread_counts.is_some_and(|counts| counts.contains(p)) {
            return self.check(TraceRule::MeshFrame, |t| t.at_exit().is_some_and(|end| t.open_exit(end)));
        }
        match (op, args) {
            (247, [merge, ..]) if self.claims.peek().is_some_and(|c| c.header == self.current) => {
                let claim = *self.claims.next().expect("peeked claim");
                if self.open.is_some() || claim.merge != *merge {
                    return false;
                }
                self.pending = Some(claim);
            }
            (224, [execution, memory, semantics]) => {
                if self.open.is_some() {
                    return self.check(TraceRule::Barrier, |_| false);
                }
                let at_exit = self.at_exit();
                let limit = at_exit.unwrap_or(self.steps.len());
                let Some(at) = Some(self.next_barrier[self.cursor]).filter(|&at| at < limit) else {
                    if !self.workgroup_barrier(*execution, *memory, *semantics) {
                        return self.check(TraceRule::Barrier, |_| false);
                    }
                    return at_exit.is_some_and(|end| self.open_exit(end));
                };
                let step = self.steps[at];
                let ok_barrier = match &self.module.values[step.value.index()].op {
                    Op::Host(HostOp::WorkgroupBarrier { scope, semantics: expected_sem, .. }) => {
                        let bits = |id: u32| self.value(id).and_then(|v| v.2);
                        let want_exec = if *scope == HostScope::Subgroup { 3 } else { 2 };
                        let near = *scope == HostScope::Device && self.device_order.reach(step.value) == Reach::Group;
                        let want_memory = if near { HostScope::Workgroup } else { *scope };
                        let exact = bits(*execution) == Some(want_exec)
                            && bits(*memory) == Some(u64::from(want_memory.spirv()))
                            && bits(*semantics).is_some_and(|s| s & u64::from(*expected_sem) == u64::from(*expected_sem));
                        let class_ok = match *scope {
                            HostScope::Device if near => self.group_barrier(0x848, *execution, *memory, *semantics),
                            HostScope::Device => self.device_barrier(0x848, *execution, *memory, *semantics),
                            HostScope::Workgroup => self.workgroup_barrier(*execution, *memory, *semantics),
                            HostScope::Subgroup => self.handoff_barrier(&[*execution, *memory, *semantics]),
                        };
                        exact && class_ok
                    }
                    Op::Mem(a) if step.action == (Action::Exchange { publish: false }) && a.space != MemSpace::Lds => {
                        self.device_barrier(0x848, *execution, *memory, *semantics)
                    }
                    op if is_barrier(op) => match self.device_order.reach(step.value) {
                        Reach::Shared => self.workgroup_barrier(*execution, *memory, *semantics),
                        Reach::Group => self.group_barrier(0x948, *execution, *memory, *semantics),
                        Reach::Device => self.device_barrier(0x948, *execution, *memory, *semantics),
                    },
                    _ => self.workgroup_barrier(*execution, *memory, *semantics),
                };
                if !ok_barrier {
                    return self.check(TraceRule::Barrier, |_| false);
                }
                if !self.advance(at) {
                    return false;
                }
                let action = step.action;
                self.cursor = at + 1;
                if self.scratch.is_some() && !self.ping_pong.barrier(action) {
                    return self.check(TraceRule::Exchange, |_| false);
                }
            }
            (224 | 225, _) => return false,
            _ => {}
        }
        if let Some((var, _)) = self.scratch {
            if let Some(p) = written_pointer(op, args).filter(|&p| self.base_variable(p) == var) {
                return self.check(TraceRule::Exchange, |t| t.scratch_store(p));
            }
            if op == 61 && let [_, _, p, ..] = args && self.base_variable(*p) == var {
                return self.check(TraceRule::Exchange, |t| t.scratch_load(*p));
            }
        }
        if let Some(vote) = self.exchange_vote
            && written_pointer(op, args).is_some_and(|p| self.base_variable(p) == vote)
        {
            return self.check(TraceRule::Exchange, |t| t.vote_write(op, args));
        }
        if let Some((pointer, &owner)) = written_pointer(op, args).and_then(|p| Some((p, self.slots.get(&p)?))) {
            return self.check(TraceRule::Broadcast, |t| t.leader_store(op, pointer, owner));
        }
        if self.effect(op, args) {
            if let (62, [p, _]) = (op, args) {
                self.counts_owed.remove(p);
            }
            if let Some(seg) = self.segment.filter(|_| self.lowers_serials()) {
                *self.elected_writes.entry(seg).or_default() += 1;
                if self.lowered_serial_atomics.iter().any(|sa| sa.elected == seg) {
                    if let Some(ptr) = written_pointer(op, args) {
                        self.elected_atomic_ptr.insert(seg, ptr);
                    }
                    if op == 230
                        && let [_, got, ptr, _, _, _, new, old] = args
                    {
                        self.elected_cas.insert(seg, (*ptr, *got, *new, *old, self.current));
                    }
                }
            }
            match &mut self.open {
                Some(d) => d.writes += 1,
                None => self.window += 1,
            }
        }
        match Seen::of(op, args) {
            Some(seen) => self.check(TraceRule::PairedBinding, |t| t.access(seen)),
            None => true,
        }
    }

    /// `OpControlBarrier(Workgroup, Workgroup, AcquireRelease | WorkgroupMemory)`.
    pub(super) fn workgroup_barrier(&self, execution: u32, memory: u32, semantics: u32) -> bool {
        self.scoped_barrier(2, execution, memory, semantics)
    }

    /// `OpControlBarrier(Workgroup, Device, required)`: `0x848` (`AcquireRelease | UniformMemory | ImageMemory`) for a
    /// host fence, plus `WorkgroupMemory` (`0x948`) for a guest barrier.
    pub(super) fn device_barrier(&self, required: u64, execution: u32, memory: u32, semantics: u32) -> bool {
        let bits = |id: u32| self.value(id).and_then(|v| v.2);
        bits(execution) == Some(2) && bits(memory) == Some(1) && bits(semantics).is_some_and(|s| s & required == required)
    }

    /// [`Self::device_barrier`] for the group's own accesses alone: `Workgroup` memory scope.
    pub(super) fn group_barrier(&self, required: u64, execution: u32, memory: u32, semantics: u32) -> bool {
        let bits = |id: u32| self.value(id).and_then(|v| v.2);
        bits(execution) == Some(2) && bits(memory) == Some(2) && bits(semantics).is_some_and(|s| s & required == required)
    }

    /// `OpControlBarrier(scope, scope, AcquireRelease | WorkgroupMemory)`.
    pub(super) fn scoped_barrier(&self, scope: u64, execution: u32, memory: u32, semantics: u32) -> bool {
        let bits = |id: u32| self.value(id).and_then(|v| v.2);
        bits(execution) == Some(scope) && bits(memory) == Some(scope) && bits(semantics).is_some_and(|s| s & 0x108 == 0x108)
    }

    pub(super) fn handoff_barrier(&self, args: &[u32]) -> bool {
        matches!(*args, [e, m, s] if self.scoped_barrier(u64::from(SUBGROUP), e, m, s))
    }

    /// The frame's entry: allocation first, then only `Output` and `Workgroup` stores and selections until its barrier.
    pub(super) fn frame_entry(&mut self, op: u16, args: &[u32], counts: bool) -> bool {
        match (op, args) {
            (5295, [_, _]) if !counts => {
                self.frame = Some(Frame::Entry { counts: true });
                true
            }
            (224, [execution, memory, semantics]) if counts => {
                self.frame = Some(Frame::Body);
                self.workgroup_barrier(*execution, *memory, *semantics)
            }
            (62, [p, _]) => counts && self.storage(*p) == Some(OUTPUT),
            (228, [p, ..]) => counts && self.storage(*p) == Some(WORKGROUP),
            (247 | 249 | 250, _) => true,
            _ => !terminator(op) && !self.effect(op, args) && !matches!(op, 224 | 225),
        }
    }

    /// A thread's own frame entry: allocation, then exactly its primitives' `Output` inits, and no barrier.
    pub(super) fn frame_alone(&mut self, op: u16, args: &[u32], allocated: bool, stores: u32, guarded: bool) -> bool {
        let next = match (op, args) {
            (5295, [_, _]) if !allocated => Frame::Alone { allocated: true, stores, guarded },
            (62, [p, _]) if allocated && stores > 0 && self.storage(*p) == Some(OUTPUT) => match stores - 1 {
                0 if !guarded => Frame::Body,
                stores => Frame::Alone { allocated, stores, guarded },
            },
            (249, _) if stores == 0 => Frame::Body,
            (247 | 249 | 250, _) if stores > 0 => return true,
            _ => return !terminator(op) && !self.effect(op, args) && !matches!(op, 224 | 225),
        };
        self.frame = Some(next);
        true
    }

    /// Inside the framed exit block, before its frame: the end of the block's steps.
    pub(super) fn at_exit(&self) -> Option<usize> {
        let (exit, end) = self.exit?;
        (self.frame == Some(Frame::Body) && self.segment == Some(exit)).then_some(end)
    }

    /// A barrier with no barrier step left in the exit block, or the first read of a thread's own counts, opens the frame's exit, after the block's every step.
    pub(super) fn open_exit(&mut self, end: usize) -> bool {
        if self.pending.is_some() || !self.advance(end) {
            return false;
        }
        self.frame = Some(Frame::Exit);
        true
    }

    /// The frame's exit: selections and `Output` stores until the block's `OpReturn`.
    pub(super) fn frame_exit(&mut self, op: u16, args: &[u32]) -> bool {
        match (op, args) {
            (253, []) => {
                self.frame = Some(Frame::Done);
                true
            }
            (62, [p, _]) => self.storage(*p) == Some(OUTPUT),
            (247 | 249 | 250, _) => true,
            _ => !terminator(op) && !self.effect(op, args) && !matches!(op, 224 | 225),
        }
    }

    pub(super) fn open_diamond(&mut self, claim: GuardShape) -> bool {
        let Some(at) = self.find(&claim.step) else {
            return false;
        };
        if !self.advance(at) {
            return false;
        }
        let step = self.steps[at];
        if self.already_guarded.contains(&step.value) {
            return false;
        }
        self.cursor = at + 1;
        let binding = if self.paired_access(&step) {
            match self.bindings.next() {
                Some(b) if b.step == step && b.predicate == claim.predicate && b.elements() > 0 => {
                    Some(Progress::new(b))
                }
                _ => return false,
            }
        } else {
            let constant = self.value(claim.predicate).and_then(|v| v.2);
            let ungated = if self.predicates_lowered {
                match &self.module.values[step.value.index()].op {
                    Op::Mem(a) => a.guard.and_then(|g| lowered_guard(self.module, g)).is_none(),
                    Op::Io(io) => {
                        self.is_lowered_mesh_export(step.value)
                            || io.guard.and_then(|g| lowered_guard(self.module, g)).is_none()
                    }
                    _ => true,
                }
            } else {
                let (masks, guard) = predicate_parts(self.module, step.value);
                masks.is_empty() && guard.is_none()
            };
            if ungated && constant != Some(1) {
                return false;
            }
            None
        };
        self.open = Some(Diamond {
            claim,
            step: at,
            writes: 0,
            binding,
        });
        self.expect_label = Some(claim.body);
        true
    }
}
