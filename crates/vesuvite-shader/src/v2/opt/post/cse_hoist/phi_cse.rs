use super::PinnedSet;
use super::pressure::PressureModel;
use crate::v2::cfg::Dominance;
use crate::v2::host::{DescFlags, DescRepr, HostModule, SliceOwner};
use crate::v2::ir::{FxMap, Op, Ty, ValueId};
use crate::v2::opt::post::simplify::{PhiArmsKey, trivial_phi_target};
use crate::v2::opt::post::{desc_meta, desc_meta_compatible, owner, owner_compatible};

const MAX_BLOCK_PHI_ROUNDS: usize = 4;

type PhiCseKey = (PhiArmsKey, Ty, SliceOwner, Option<DescRepr>, DescFlags);

#[derive(Default)]
pub(super) struct PhiCseScratch {
    phi_seen: FxMap<PhiCseKey, ValueId>,
    arms: Vec<(usize, usize, ValueId)>,
}

#[inline]
fn resolve(resolved: &[ValueId], mut v: ValueId) -> ValueId {
    loop {
        let next = resolved[v.index()];
        if next == v {
            return v;
        }
        v = next;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn fold_block_phis(
    host: &HostModule,
    dom: &Dominance,
    pinned: &PinnedSet,
    pressure: &PressureModel,
    bi: usize,
    dead: &mut [bool],
    resolved: &mut [ValueId],
    replaced: &mut [Option<ValueId>],
    scratch: &mut PhiCseScratch,
) -> usize {
    let insts = &host.module.blocks[bi].instructions;
    let phi_end = insts
        .iter()
        .take_while(|&&id| matches!(host.module.values[id.index()].op, Op::Phi(_) | Op::DescriptorPhi(_)))
        .count();
    if phi_end == 0 {
        return 0;
    }

    let block_pinned = pinned.is_block(bi);
    for _ in 0..MAX_BLOCK_PHI_ROUNDS {
        scratch.phi_seen.clear();
        let mut round_changed = false;

        for &id in &insts[..phi_end] {
            if dead[id.index()] {
                continue;
            }
            let v = &host.module.values[id.index()];
            let Op::Phi(arms) = &v.op else {
                continue;
            };
            if v.guard.is_some() || arms.is_empty() {
                continue;
            }
            let foldable = !block_pinned && pinned.is_foldable_phi(id);

            if foldable
                && let Some(target) = trivial_phi_target(id, arms, &mut |u| resolve(resolved, u))
                && target != id
                && !dead[target.index()]
                && !pinned.is_twin(target)
                && host.module.values[target.index()].ty == v.ty
                && owner_compatible(host, id, target)
                && desc_meta_compatible(host, id, target)
                && pressure
                    .def_block(target)
                    .is_some_and(|tb| tb != bi && dom.dominates(tb, bi))
            {
                dead[id.index()] = true;
                resolved[id.index()] = target;
                replaced[id.index()] = Some(target);
                round_changed = true;
                continue;
            }

            let arms_key = PhiArmsKey::from_arms(id, arms, &mut |u| resolve(resolved, u), &mut scratch.arms);
            let (repr, flags) = desc_meta(host, id);
            let key: PhiCseKey = (arms_key, v.ty, owner(host, id), repr, flags);
            if let Some(&earlier) = scratch.phi_seen.get(&key) {
                if foldable
                    && earlier != id
                    && !dead[earlier.index()]
                    && !pinned.is_twin(earlier)
                    && host.module.values[earlier.index()].ty == v.ty
                    && owner_compatible(host, id, earlier)
                    && desc_meta_compatible(host, id, earlier)
                {
                    dead[id.index()] = true;
                    resolved[id.index()] = earlier;
                    replaced[id.index()] = Some(earlier);
                    round_changed = true;
                }
            } else if !pinned.is_twin(id) {
                scratch.phi_seen.insert(key, id);
            }
        }

        if !round_changed {
            break;
        }
    }

    phi_end
}
