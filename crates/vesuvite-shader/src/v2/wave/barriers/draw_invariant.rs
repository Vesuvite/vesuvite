//! Values all invocations of one draw that run one instance of them compute alike.
use super::uniformity::DivergentRegions;
use super::{positions, stable_loads};
use crate::v2::cfg::Terminator;
use crate::v2::ir::{DescriptorArm, Input, MemOp, MemSpace, Module, Op, ResourceProvenance, SysValue, ValueId};
use crate::v2::wave::dependence::for_each_addressing;

/// Root and user data, constants, scalar loads at such addresses that nothing in the module can write, pure functions of those, and joins
/// and loop counters only such values steer.
/// No wave operation, lane mask or interpolant is one: a console wave agreeing on a value says nothing about the other lanes of a host subgroup.
pub(in crate::v2) struct DrawInvariant {
    value: Vec<bool>,
}

impl DrawInvariant {
    /// Greatest fixed point: every value starts alike, and what differs takes its users and the joins its branches decide with it.
    pub(in crate::v2) fn solve(m: &Module) -> Self {
        let at = positions(m);
        let stable = stable_loads(m, &at);
        let mut value = vec![true; m.values.len()];
        let mut lost = Vec::new();
        let mut users: Vec<(ValueId, ValueId)> = Vec::new();
        for i in 0..m.values.len() {
            let v = ValueId(i as u32);
            if at[i].is_none() || !derives(m, &stable, v, |x| users.push((x, v))) {
                value[i] = false;
                lost.push(v);
            }
        }
        users.sort_unstable();
        let mut branches: Vec<(ValueId, usize)> = Vec::new();
        for (b, block) in m.blocks.iter().enumerate() {
            match block.terminator {
                Terminator::If { condition: x, .. } | Terminator::Switch { selector: x, .. } => branches.push((x, b)),
                _ => {}
            }
        }
        branches.sort_unstable();
        let mut post = None;
        let mut regions = DivergentRegions::new(m, &mut post);
        let mut joins = vec![true; m.blocks.len()];
        while let Some(v) = lost.pop() {
            for &(_, user) in &users[users.partition_point(|u| u.0 < v)..users.partition_point(|u| u.0 <= v)] {
                if std::mem::replace(&mut value[user.index()], false) {
                    lost.push(user);
                }
            }
            for &(_, b) in &branches[branches.partition_point(|x| x.0 < v)..branches.partition_point(|x| x.0 <= v)] {
                let mut split = |j: usize| {
                    if std::mem::replace(&mut joins[j], false) {
                        lost.extend(m.blocks[j].instructions.iter().copied().filter(|id| {
                            matches!(m.values[id.index()].op, Op::Phi(_) | Op::DescriptorPhi(_)) && std::mem::replace(&mut value[id.index()], false)
                        }));
                    }
                };
                if let Some(join) = regions.of_branch(b, &mut split) {
                    split(join);
                }
            }
        }
        Self { value }
    }

    pub(in crate::v2) fn holds(&self, v: ValueId) -> bool {
        self.value[v.index()]
    }
}

/// Whether `v` is alike once every value `dep` visits is, and for a join once its control is.
fn derives(m: &Module, stable: &[bool], v: ValueId, mut dep: impl FnMut(ValueId)) -> bool {
    let value = &m.values[v.index()];
    // A lane its guard leaves out reads zero.
    if value.guard.is_some() {
        return false;
    }
    match &value.op {
        Op::Bits(_)
        | Op::Input(Input::UserSgpr(_))
        | Op::Sys(SysValue::Pc(_))
        | Op::Descriptor(ResourceProvenance::Root { .. } | ResourceProvenance::ImmediateSampler(_)) => {}
        Op::Descriptor(ResourceProvenance::Table { index, .. } | ResourceProvenance::Heap { index, .. }) => dep(*index),
        Op::Phi(arms) => arms.iter().for_each(|&(_, a)| dep(a)),
        Op::DescriptorPhi(arms) => {
            for (_, arm) in arms {
                let DescriptorArm::Bound(a) = arm else { return false };
                dep(*a);
            }
        }
        Op::Select { .. }
        | Op::Compose(_)
        | Op::Extract { .. }
        | Op::Bitcast(_)
        | Op::DescWord { .. }
        | Op::Int(..)
        | Op::Fp(..)
        | Op::Cvt(..) => value.op.for_each_operand(dep),
        Op::Loaded(e) => dep(e.0),
        // A scalar load runs in every invocation that reaches it, whatever its lane mask; any other load reads zero outside it.
        Op::Mem(a) => {
            if a.op != MemOp::Load || a.space != MemSpace::Scalar || a.guard.is_some() || !stable[v.index()] {
                return false;
            }
            for_each_addressing(a, dep);
        }
        _ => return false,
    }
    true
}
