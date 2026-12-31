use super::fences::{all_or_none, entry_or_none, stable_loads};
use super::positions;
use crate::v2::cfg::{Dominance, Terminator};
use crate::v2::ir::{
    DescriptorArm, FxMap, HostOp, Input, IntOp, LaneOp, MaskOp, Module, Op, ResourceProvenance, SysValue, ValueId,
};
use crate::v2::wave::dependence::{decided_compare, for_each_addressing};

/// Workgroup-uniform values and blocks whose visits are equal across every subgroup of a workgroup.
pub struct Uniformity {
    pub value: Vec<bool>,
    pub block: Vec<bool>,
}

/// The blocks a branch may split the lanes over: those its edges reach before its post-dominator.
pub(super) struct DivergentRegions<'a> {
    m: &'a Module,
    post: &'a mut Option<Dominance>,
    seen: Vec<u32>,
    stamp: u32,
    work: Vec<usize>,
}

impl<'a> DivergentRegions<'a> {
    /// `post` keeps the post-dominators for the next solve.
    pub(super) fn new(m: &'a Module, post: &'a mut Option<Dominance>) -> Self {
        Self { m, post, seen: vec![0; m.blocks.len()], stamp: 0, work: Vec::new() }
    }

    /// Visit every block of the branch ending `x` once; returns the block its lanes meet in again.
    pub(super) fn of_branch(&mut self, x: usize, mut visit: impl FnMut(usize)) -> Option<usize> {
        let nb = self.m.blocks.len();
        let join = self.post.get_or_insert_with(|| Dominance::post(self.m)).idom(x);
        self.stamp += 1;
        self.work.clear();
        self.work.extend(self.m.blocks[x].terminator.edges().map(|e| e.to.0));
        while let Some(r) = self.work.pop() {
            if Some(r) == join || r >= nb || std::mem::replace(&mut self.seen[r], self.stamp) == self.stamp {
                continue;
            }
            visit(r);
            self.work.extend(self.m.blocks[r].terminator.edges().map(|e| e.to.0));
        }
        join.filter(|&j| j < nb)
    }
}

impl Uniformity {
    /// Greatest fixed point: constants, root user data, group ids and loads no concurrent write can change, closed under pure ops.
    pub fn analyze(m: &Module) -> Self {
        let at = positions(m);
        let stable = stable_loads(m, &at);
        let mut post = None;
        Self::solve_with(m, &at, &stable, &mut post)
    }

    pub(super) fn solve_with(
        m: &Module,
        at: &[Option<(usize, usize)>],
        stable: &[bool],
        post: &mut Option<Dominance>,
    ) -> Self {
        Self::solve_from(m, at, stable, post, &[])
    }

    /// `solve_with`, taking `known` values of this module as uniform wherever every invocation runs them.
    pub(super) fn solve_from(
        m: &Module,
        at: &[Option<(usize, usize)>],
        stable: &[bool],
        post: &mut Option<Dominance>,
        known: &[bool],
    ) -> Self {
        let n = m.values.len();
        let nb = m.blocks.len();
        let mut value = vec![true; n];
        let mut block = vec![true; nb];
        let mut decided = vec![false; n];
        let mut queue: Vec<usize> = Vec::new();
        for i in 0..n {
            let v = &m.values[i];
            if at[i].is_none() {
                value[i] = false;
                queue.push(i);
                continue;
            }
            let proven = known.get(i).copied().unwrap_or(false);
            if v.guard.is_none()
                && (proven || matches!(v.op, Op::Int(IntOp::Cmp { .. }, _)) && decided_compare(m, ValueId(i as u32)).is_some())
            {
                decided[i] = true;
                continue;
            }
            if !Self::derives_with(m, at, ValueId(i as u32), &value, stable, false) {
                value[i] = false;
                queue.push(i);
            }
        }
        let mut edges: Vec<(u32, u32)> = Vec::new();
        let mut deps: Vec<ValueId> = Vec::new();
        for i in 0..n {
            if !value[i] || decided[i] {
                continue;
            }
            deps.clear();
            collect_uniformity_deps(m, ValueId(i as u32), &mut deps);
            for &d in &deps {
                if d.index() < n {
                    edges.push((d.0, i as u32));
                }
            }
        }
        let mut users_off = vec![0u32; n + 1];
        for &(d, _) in &edges {
            users_off[d as usize + 1] += 1;
        }
        for i in 0..n {
            users_off[i + 1] += users_off[i];
        }
        let mut write_pos = users_off[..n].to_vec();
        let mut users_val = vec![0u32; edges.len()];
        for &(d, u) in &edges {
            let slot = &mut write_pos[d as usize];
            users_val[*slot as usize] = u;
            *slot += 1;
        }
        let mut branch_done = vec![false; nb];
        let mut cond_branches: FxMap<u32, Vec<usize>> = FxMap::default();
        let mut regions = DivergentRegions::new(m, post);
        let mut fire_branch = |x: usize, block: &mut [bool], value: &mut [bool], queue: &mut Vec<usize>| {
            if std::mem::replace(&mut branch_done[x], true) {
                return;
            }
            let join = regions.of_branch(x, |r| {
                if std::mem::replace(&mut block[r], false) {
                    for &id in &m.blocks[r].instructions {
                        let idx = id.index();
                        if value[idx] {
                            let v = &m.values[idx];
                            let block_free = v.guard.is_none() && matches!(v.op, Op::Bits(_));
                            if !block_free {
                                value[idx] = false;
                                queue.push(idx);
                            }
                        }
                    }
                }
            });
            if let Some(j) = join {
                for &id in &m.blocks[j].instructions {
                    if matches!(m.values[id.index()].op, Op::Phi(_) | Op::DescriptorPhi(_))
                        && std::mem::replace(&mut value[id.index()], false)
                    {
                        queue.push(id.index());
                    }
                }
            }
        };
        for (x, b) in m.blocks.iter().enumerate() {
            let condition = match b.terminator {
                Terminator::If { condition, .. } => condition,
                Terminator::Switch { selector, .. } => selector,
                _ => continue,
            };
            if !value.get(condition.index()).copied().unwrap_or(false) {
                fire_branch(x, &mut block, &mut value, &mut queue);
            } else {
                cond_branches.entry(condition.0).or_default().push(x);
            }
        }
        while let Some(u) = queue.pop() {
            let start = users_off[u] as usize;
            let end = users_off[u + 1] as usize;
            for &w in &users_val[start..end] {
                let wi = w as usize;
                if !value[wi] {
                    continue;
                }
                if !Self::derives_with(m, at, ValueId(w), &value, stable, decided[wi]) {
                    value[wi] = false;
                    queue.push(wi);
                }
            }
            if let Some(branches) = cond_branches.get(&(u as u32)) {
                for &x in branches {
                    fire_branch(x, &mut block, &mut value, &mut queue);
                }
            }
        }
        Self { value, block }
    }

    fn derives_with(
        m: &Module,
        at: &[Option<(usize, usize)>],
        id: ValueId,
        uniform: &[bool],
        stable: &[bool],
        decided_cmp: bool,
    ) -> bool {
        let v = &m.values[id.index()];
        let ok = |x: &ValueId| uniform.get(x.index()).copied().unwrap_or(false);
        if v.guard.is_some() {
            return false;
        }
        if decided_cmp {
            return true;
        }
        match &v.op {
            Op::Bits(_) | Op::EntryEffect => true,
            Op::Input(Input::UserSgpr(_)) => true,
            Op::Sys(SysValue::WorkgroupId(_) | SysValue::GroupInfo | SysValue::Pc(_)) => true,
            Op::Phi(arms) => arms.iter().all(|(_, a)| ok(a)),
            Op::DescriptorPhi(arms) => arms.iter().all(|(_, arm)| match arm {
                DescriptorArm::Bound(a) => ok(a),
                _ => false,
            }),
            Op::Select { .. }
            | Op::Compose(_)
            | Op::Extract { .. }
            | Op::Bitcast(_)
            | Op::DescWord { .. }
            | Op::Int(..)
            | Op::Fp(..)
            | Op::Cvt(..) => v.op.operands().all(|a| ok(&a)),
            Op::Descriptor(ResourceProvenance::Root { .. } | ResourceProvenance::ImmediateSampler(_)) => true,
            Op::Descriptor(
                ResourceProvenance::Table { index, .. } | ResourceProvenance::Heap { index, .. },
            ) => ok(index),
            Op::Loaded(e) => ok(&e.0),
            // An excluded lane's result is zero, so its lane set must be entry-or-none like the address.
            Op::Mem(a) => {
                if !stable[id.index()] {
                    return false;
                }
                let mut addr_ok = true;
                for_each_addressing(a, |x| addr_ok &= ok(&x));
                addr_ok && entry_or_none(m, a.lanes.0, uniform, 8)
            }
            Op::Mask(MaskOp::Any, a) => all_or_none(m, at, a.as_slice()[0], id, uniform, 8),
            Op::Host(HostOp::SubgroupAny { exec } | HostOp::LaneBit { mask: exec, .. }) => {
                all_or_none(m, at, *exec, id, uniform, 8)
            }
            Op::Host(
                HostOp::PushWord { .. }
                | HostOp::HostBlockAddress { .. }
                | HostOp::TableWord { .. },
            ) => true,
            Op::Host(
                HostOp::HeapWord { .. }
                | HostOp::RecordCount { .. }
                | HostOp::SlotDesc { .. },
            ) => v.op.operands().all(|a| ok(&a)),
            Op::Host(HostOp::LaneFetch { op: LaneOp::ReadFirst | LaneOp::Read, args, .. }) => {
                ok(&args.as_slice()[0])
            }
            Op::Host(_) => false,
            // An all-or-none mask holds every evaluating invocation or none, so each one's bit is the uniform selecting condition.
            Op::Mask(MaskOp::LaneBit, a) => all_or_none(m, at, a.as_slice()[0], id, uniform, 8),
            Op::Lane(LaneOp::ReadFirst | LaneOp::Read, a) => ok(&a.as_slice()[0]),
            Op::Input(Input::Attribute { .. })
            | Op::Refused(_)
            | Op::Sys(_)
            | Op::EntryExec
            | Op::Slot(_)
            | Op::Mask(..)
            | Op::Lane(..)
            | Op::Io(_) => false,
        }
    }
}

fn collect_entry_or_none_deps(m: &Module, id: ValueId, depth: u8, out: &mut Vec<ValueId>) {
    if depth == 0 {
        return;
    }
    let Some(v) = m.values.get(id.index()) else {
        return;
    };
    if v.guard.is_some() {
        return;
    }
    match &v.op {
        Op::Mask(MaskOp::And | MaskOp::Or | MaskOp::AndN2, a) => {
            for &x in a.as_slice() {
                collect_entry_or_none_deps(m, x, depth - 1, out);
            }
        }
        Op::Select { condition, yes, no } => {
            out.push(*condition);
            collect_entry_or_none_deps(m, *yes, depth - 1, out);
            collect_entry_or_none_deps(m, *no, depth - 1, out);
        }
        _ => {}
    }
}

fn collect_all_or_none_deps(m: &Module, id: ValueId, depth: u8, out: &mut Vec<ValueId>) {
    if depth == 0 {
        return;
    }
    let Some(v) = m.values.get(id.index()) else {
        return;
    };
    if v.guard.is_some() {
        return;
    }
    match &v.op {
        Op::Mask(MaskOp::Ballot, a) => out.extend_from_slice(a.as_slice()),
        Op::Mask(MaskOp::And | MaskOp::Or | MaskOp::AndN2, a) => {
            for &x in a.as_slice() {
                collect_all_or_none_deps(m, x, depth - 1, out);
            }
        }
        Op::Select { condition, yes, no } => {
            out.push(*condition);
            collect_all_or_none_deps(m, *yes, depth - 1, out);
            collect_all_or_none_deps(m, *no, depth - 1, out);
        }
        _ => {}
    }
}

fn collect_uniformity_deps(m: &Module, id: ValueId, out: &mut Vec<ValueId>) {
    let v = &m.values[id.index()];
    match &v.op {
        Op::Phi(arms) => out.extend(arms.iter().map(|&(_, a)| a)),
        Op::DescriptorPhi(arms) => {
            for (_, arm) in arms {
                if let DescriptorArm::Bound(a) = arm {
                    out.push(*a);
                }
            }
        }
        Op::Select { .. }
        | Op::Compose(_)
        | Op::Extract { .. }
        | Op::Bitcast(_)
        | Op::DescWord { .. }
        | Op::Int(..)
        | Op::Fp(..)
        | Op::Cvt(..) => v.op.for_each_operand(|a| out.push(a)),
        Op::Descriptor(ResourceProvenance::Table { index, .. } | ResourceProvenance::Heap { index, .. }) => {
            out.push(*index);
        }
        Op::Loaded(e) => out.push(e.0),
        Op::Mem(a) => {
            for_each_addressing(a, |x| out.push(x));
            collect_entry_or_none_deps(m, a.lanes.0, 8, out);
        }
        Op::Mask(MaskOp::Any | MaskOp::LaneBit, a) => collect_all_or_none_deps(m, a.as_slice()[0], 8, out),
        Op::Host(HostOp::SubgroupAny { exec } | HostOp::LaneBit { mask: exec, .. }) => {
            collect_all_or_none_deps(m, *exec, 8, out)
        }
        Op::Host(
            HostOp::HeapWord { .. }
            | HostOp::RecordCount { .. }
            | HostOp::SlotDesc { .. },
        ) => v.op.for_each_operand(|a| out.push(a)),
        Op::Host(HostOp::LaneFetch { op: LaneOp::ReadFirst | LaneOp::Read, args, .. }) => {
            out.push(args.as_slice()[0])
        }
        Op::Lane(LaneOp::ReadFirst | LaneOp::Read, a) => out.push(a.as_slice()[0]),
        _ => {}
    }
}
