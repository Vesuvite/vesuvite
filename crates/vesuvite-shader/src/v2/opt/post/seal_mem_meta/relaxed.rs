use crate::v2::host::{DescFlags, HostModule, RelaxedView, ViewFacts, mem_writes_buffer};
use crate::v2::ir::{DescKind, FxMap, MemAccess, Module, Op, ResourceProvenance, Ty, ValueId};
use crate::v2::schedule::every_descriptor_leaf;
use crate::v2::wave::barriers::distinct_provenance;
use std::cell::RefCell;

/// The bindings the module's live buffer writes and atomics reach; `None` when one has no proven binding.
type Written = Option<Vec<ResourceProvenance>>;

/// Decides which loads no barrier need make a write visible to, under the first `RelaxedView` whose obligation they meet.
pub(super) struct RelaxedLoads<'a> {
    m: &'a Module,
    written: Written,
    facts: ViewFacts,
    unwritten: FxMap<ValueId, bool>,
}

impl<'a> RelaxedLoads<'a> {
    pub(super) fn new(host: &'a HostModule, live: &[bool]) -> Self {
        let m = &host.module;
        Self { m, written: written_bindings(m, live), facts: ViewFacts::of(host), unwritten: FxMap::default() }
    }

    pub(super) fn admits(&mut self, load: ValueId, a: &MemAccess, d: ValueId, flags: DescFlags) -> Option<RelaxedView> {
        if self.m.values[d.index()].ty != Ty::Desc(DescKind::Buffer) || !flags.contains(DescFlags::READ_ONLY) {
            return None;
        }
        if self.facts.admits(self.m, load, a, RelaxedView::Constant) && self.never_written(d) {
            return Some(RelaxedView::Constant);
        }
        [RelaxedView::Early, RelaxedView::Unsynced].into_iter().find(|&view| self.facts.admits(self.m, load, a, view))
    }

    /// No live buffer write can go through a binding `d` holds.
    fn never_written(&mut self, d: ValueId) -> bool {
        let (m, written) = (self.m, &self.written);
        *self.unwritten.entry(d).or_insert_with(|| {
            written.as_ref().is_some_and(|w| every_descriptor_leaf(m, d, |r| w.iter().all(|x| distinct_provenance(m, r, x))))
        })
    }
}

fn written_bindings(m: &Module, live: &[bool]) -> Written {
    let leaves = RefCell::new(Vec::new());
    for (v, _) in m.values.iter().zip(live).filter(|(_, live)| **live) {
        let Op::Mem(a) = &v.op else { continue };
        if !mem_writes_buffer(m, a) {
            continue;
        }
        let bound = every_descriptor_leaf(m, a.descriptor?, |p| {
            let mut leaves = leaves.borrow_mut();
            if !leaves.contains(p) {
                leaves.push(p.clone());
            }
            true
        });
        if !bound {
            return None;
        }
    }
    Some(leaves.into_inner())
}
