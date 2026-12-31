//! The sealed push plan against the live module: each word that is read has its place, each place its reader, and constants end where they are read.
use super::{HostLivenessOpts, HostModule, plan_side, root_words};
use crate::HwStage;
use crate::v2::contracts::{Phase, V2Error, refuse};
use crate::v2::ir::{FxSet, HostOp, Op, PushKey};
use crate::v2::opt::post::constant_ends;
use crate::v2::root_reach::far_root_reads;
use vesuvite_gpu_abi::push_plan::{Kind, What};
use vesuvite_gpu_abi::view_record::{WORD_SHAPE, WORD_SLOT};

impl HostModule {
    /// Nothing before the plan is sealed: until then words come and go.
    pub(super) fn verify_push_plan(&self) -> Result<(), V2Error> {
        self.push_plan_fault().map_or(Ok(()), |fault| Err(refuse(Phase::Wave, fault)))
    }

    fn push_plan_fault(&self) -> Option<&'static str> {
        let plan = self.mem_meta.push_plan.as_ref()?;
        let m = &self.module;
        if plan.check().is_err() {
            return Some("the push plan breaks a rule of its own");
        }
        if plan_side(m.stage) != Some(plan.side) {
            return Some("push plan of another stage");
        }
        if root_words(m).ok().as_ref() != Some(&plan.roots) {
            return Some("push plan with the root words of another layout");
        }
        let live = self.entry_liveness(HostLivenessOpts::EMIT, None);
        let ends = match constant_ends(self, &live) {
            Ok(ends) => ends,
            Err(fault) => return Some(fault),
        };
        let pushed = |slot| plan.words.iter().any(|w| w.slot == slot && w.what.kind() != Kind::Check);
        let (mut read, mut in_memory, mut persistent_read) = (FxSet::default(), FxSet::default(), false);
        for (_, v) in live.iter().zip(&m.values).filter(|(live, _)| **live) {
            match v.op {
                Op::Host(HostOp::PushWord { key }) => {
                    let placed = match key {
                        PushKey::QuadMask => m.stage == HwStage::Ps,
                        PushKey::Root { slot, dword } => plan.root(slot).and_then(|root| root.word(dword.into())).is_some(),
                        PushKey::Plan { slot, entry, kind, .. } => {
                            read.insert((slot, entry, kind));
                            key.names_a_word() && plan.place(slot, entry, kind).is_some()
                        }
                    };
                    if !placed {
                        return Some("push word outside the push plan");
                    }
                }
                Op::Host(HostOp::TableWord { slot, entry, word }) => {
                    if usize::from(word) == WORD_SLOT && pushed(slot) {
                        return Some("a slot read in memory from a table that is pushed");
                    }
                    persistent_read |= plan.persistent == Some(slot);
                    // A pushed table holds no strides, so only they may still be read in memory.
                    if plan.persistent != Some(slot) && !(pushed(slot) && usize::from(word) == WORD_SHAPE) {
                        in_memory.insert((slot, entry));
                    }
                }
                _ => {}
            }
        }
        if plan.persistent.is_some() != persistent_read {
            return Some("push plan with a persistent table nobody reads");
        }
        if in_memory.len() != usize::from(plan.left_in_memory) {
            return Some("push plan that miscounts what is left in memory");
        }
        if far_root_reads(self, &live) != Ok(plan.far_root_reads) {
            return Some("push plan that miscounts the reads far behind a root view");
        }
        let unread = |w: &&vesuvite_gpu_abi::push_plan::PlanWord| match w.what {
            What::Constant { end } => ends.get(&(w.slot, w.entry, true)) != Some(&end),
            What::Check { end } => ends.get(&(w.slot, w.entry, false)) != Some(&end),
            _ => !read.contains(&(w.slot, w.entry, w.what.kind())),
        };
        if plan.words.iter().any(|w| unread(&w)) {
            return Some("push plan with a word nobody reads, or constants that end elsewhere");
        }
        let planned = |&(slot, entry, pushed): &(u8, u16, bool)| {
            plan.words.iter().any(|w| (w.slot, w.entry) == (slot, entry) && w.what.kind() == if pushed { Kind::Constant } else { Kind::Check })
        };
        (!ends.keys().all(planned)).then_some("constants by address the push plan does not name")
    }
}
