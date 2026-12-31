use super::trace::EmissionTrace;
use super::trace_tables::SHIFT_LEFT_LOGICAL;
use crate::v2::ir::FxSet;

const LOCAL_INVOCATION_INDEX: u32 = 29;
const SUBGROUP_ID: u32 = 40;
const SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;

/// The ids holding this invocation's unique index: `SubgroupId << shift | SubgroupLocalInvocationId` when `subgroup_logical`, else `LocalInvocationIndex`.
#[derive(Debug, Default)]
pub(super) struct InvocationIndex {
    subgroup_logical: bool,
    shift: u32,
    index_vars: FxSet<u32>,
    subgroup_vars: FxSet<u32>,
    lane_vars: FxSet<u32>,
    subgroups: FxSet<u32>,
    lanes: FxSet<u32>,
    bases: FxSet<u32>,
    ids: FxSet<u32>,
}

impl InvocationIndex {
    pub(super) fn new(subgroup_logical: bool, shift: u32) -> Self {
        Self { subgroup_logical, shift, ..Self::default() }
    }

    pub(super) fn contains(&self, id: u32) -> bool {
        self.ids.contains(&id)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// `OpDecorate var BuiltIn builtin`; only the builtins this route numbers invocations by count.
    pub(super) fn decorated(&mut self, var: u32, builtin: u32) {
        match (builtin, self.subgroup_logical) {
            (LOCAL_INVOCATION_INDEX, false) => self.index_vars.insert(var),
            (SUBGROUP_ID, true) => self.subgroup_vars.insert(var),
            (SUBGROUP_LOCAL_INVOCATION_ID, true) => self.lane_vars.insert(var),
            _ => false,
        };
    }
}

impl EmissionTrace<'_> {
    /// Record the loads and the `shift`/`or` that build the invocation index.
    pub(super) fn invocation_index(&mut self, op: u16, args: &[u32]) {
        if self.scratch.is_none() && self.lds_init.is_none() {
            return;
        }
        let x = &mut self.invocations;
        match (op, args) {
            (61, &[_, id, var, ..]) => {
                if x.index_vars.contains(&var) {
                    x.ids.insert(id);
                } else if x.subgroup_vars.contains(&var) {
                    x.subgroups.insert(id);
                } else if x.lane_vars.contains(&var) {
                    x.lanes.insert(id);
                }
            }
            (SHIFT_LEFT_LOGICAL, &[_, id, a, by]) if x.subgroups.contains(&a) => {
                if self.defs.bits(by) == Some(u64::from(x.shift)) {
                    x.bases.insert(id);
                }
            }
            (197, &[_, id, a, b])
                if (x.bases.contains(&a) && x.lanes.contains(&b)) || (x.bases.contains(&b) && x.lanes.contains(&a)) =>
            {
                x.ids.insert(id);
            }
            _ => {}
        }
    }
}
