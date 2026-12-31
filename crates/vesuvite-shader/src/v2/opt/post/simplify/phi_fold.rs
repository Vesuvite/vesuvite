use super::{SimplifyPinned, bits_of, can_forward, resolve, width_mask};
use crate::v2::cfg::{Dominance, EdgeId};
use crate::v2::host::{DescFlags, DescRepr, HostModule, SliceOwner};
use crate::v2::ir::{FxMap, Module, Op, Scalar, Ty, Value, ValueId};
use crate::v2::opt::post::{alloc_value, desc_meta, owner};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(in crate::v2::opt::post) enum PhiArmsKey {
    Inline([(usize, usize, ValueId); 4], u8),
    Heap(Box<[(usize, usize, ValueId)]>),
}

impl PhiArmsKey {
    pub(in crate::v2::opt::post) fn from_arms(
        id: ValueId,
        arms: &[(EdgeId, ValueId)],
        resolve_fn: &mut impl FnMut(ValueId) -> ValueId,
        scratch: &mut Vec<(usize, usize, ValueId)>,
    ) -> Self {
        if arms.len() <= 4 {
            let mut buf = [(0usize, 0usize, ValueId(0)); 4];
            for (dst, &(edge, raw_arm)) in buf.iter_mut().zip(arms) {
                let arm = resolve_fn(raw_arm);
                let norm = if arm == id { ValueId(u32::MAX) } else { arm };
                *dst = (edge.from.0, edge.successor, norm);
            }
            buf[..arms.len()].sort_unstable_by_key(|&(f, s, _)| (f, s));
            Self::Inline(buf, arms.len() as u8)
        } else {
            scratch.clear();
            scratch.extend(arms.iter().map(|&(edge, raw_arm)| {
                let arm = resolve_fn(raw_arm);
                let norm = if arm == id { ValueId(u32::MAX) } else { arm };
                (edge.from.0, edge.successor, norm)
            }));
            scratch.sort_unstable_by_key(|&(f, s, _)| (f, s));
            Self::Heap(scratch.as_slice().into())
        }
    }
}

pub(in crate::v2::opt::post) fn trivial_phi_target(
    id: ValueId,
    arms: &[(EdgeId, ValueId)],
    resolve_fn: &mut impl FnMut(ValueId) -> ValueId,
) -> Option<ValueId> {
    let mut common: Option<ValueId> = None;
    for &(_, raw_arm) in arms {
        let arm = resolve_fn(raw_arm);
        if arm == id {
            continue;
        }
        match common {
            None => common = Some(arm),
            Some(prev) if prev == arm => {}
            Some(_) => return None,
        }
    }
    common
}

type PhiCseKey = (PhiArmsKey, Ty, SliceOwner, Option<DescRepr>, DescFlags);

pub(super) struct PhiFoldState {
    dom: Dominance,
    def_block: Vec<usize>,
    entry: usize,
    entry_offset: usize,
    entry_consts: FxMap<(Ty, u64), ValueId>,
    new_entry_consts: Vec<ValueId>,
    phi_seen: FxMap<PhiCseKey, ValueId>,
    scratch: Vec<(usize, usize, ValueId)>,
}

fn entry_header_end(m: &Module) -> usize {
    m.blocks[m.entry.0]
        .instructions
        .iter()
        .take_while(|&&id| {
            matches!(
                m.values[id.index()].op,
                Op::EntryEffect
                    | Op::EntryExec
                    | Op::Input(_)
                    | Op::Slot(_)
                    | Op::Phi(_)
                    | Op::DescriptorPhi(_)
            )
        })
        .count()
}

fn strictly_dominates(dom: &Dominance, def_block: &[usize], target: ValueId, bi: usize) -> bool {
    let tb = def_block[target.index()];
    tb != usize::MAX && tb != bi && dom.dominates(tb, bi)
}

impl PhiFoldState {
    pub(super) fn maybe_new(host: &HostModule, pinned: &SimplifyPinned) -> Option<Self> {
        let has_foldable_phi = host.module.values.iter().enumerate().any(|(i, v)| {
            matches!(v.op, Op::Phi(_)) && !pinned.is_kept(ValueId(i as u32))
        });
        if !has_foldable_phi {
            return None;
        }
        let dom = Dominance::forward(&host.module);
        let mut def_block = vec![usize::MAX; host.module.values.len()];
        for (bi, blk) in host.module.blocks.iter().enumerate() {
            for &id in &blk.instructions {
                def_block[id.index()] = bi;
            }
        }
        let entry = host.module.entry.0;
        let entry_offset = host
            .module
            .blocks
            .get(entry)
            .and_then(|b| b.instructions.first())
            .map_or(0, |&id| host.module.values[id.index()].offset);
        let mut entry_consts: FxMap<(Ty, u64), ValueId> = FxMap::default();
        if let Some(eb) = host.module.blocks.get(entry) {
            for &cid in &eb.instructions {
                let v = &host.module.values[cid.index()];
                if v.guard.is_none()
                    && let Op::Bits(raw_k) = v.op
                    && let Ty::S(s) = v.ty
                    && !pinned.is_twin(cid)
                    && owner(host, cid) == SliceOwner::Shared
                    && desc_meta(host, cid) == (None, DescFlags::NONE)
                {
                    let k = if s == Scalar::Bool {
                        u64::from(raw_k != 0)
                    } else {
                        raw_k & width_mask(s.bits())
                    };
                    entry_consts.entry((v.ty, k)).or_insert(cid);
                }
            }
        }
        Some(Self {
            dom,
            def_block,
            entry,
            entry_offset,
            entry_consts,
            new_entry_consts: Vec::new(),
            phi_seen: FxMap::default(),
            scratch: Vec::new(),
        })
    }

    pub(super) fn fold_block_phis(
        &mut self,
        host: &mut HostModule,
        pinned: &SimplifyPinned,
        bi: usize,
        to: &mut Vec<ValueId>,
        pairs: &mut Vec<(ValueId, ValueId)>,
    ) -> (usize, bool) {
        let phi_end = host.module.blocks[bi]
            .instructions
            .iter()
            .take_while(|&&id| matches!(host.module.values[id.index()].op, Op::Phi(_) | Op::DescriptorPhi(_)))
            .count();
        if phi_end == 0 || !self.dom.reachable(bi) {
            return (phi_end, false);
        }
        self.phi_seen.clear();
        let mut changed = false;
        let entry_dominates = self.entry != bi && self.dom.dominates(self.entry, bi);

        for ii in 0..phi_end {
            let id = host.module.blocks[bi].instructions[ii];
            if to[id.index()] != id {
                continue;
            }
            let (ty, guarded, is_phi) = {
                let v = &host.module.values[id.index()];
                (v.ty, v.guard.is_some(), matches!(v.op, Op::Phi(_)))
            };
            if !is_phi || guarded {
                continue;
            }
            let foldable = !pinned.is_kept(id) && !pinned.is_block(bi);

            if foldable {
                let p1_target = {
                    let Op::Phi(arms) = &host.module.values[id.index()].op else { unreachable!() };
                    (!arms.is_empty()).then(|| trivial_phi_target(id, arms, &mut |u| resolve(to, u))).flatten()
                };
                if let Some(target) = p1_target
                    && strictly_dominates(&self.dom, &self.def_block, target, bi)
                    && can_forward(host, pinned, id, target)
                {
                    to[id.index()] = target;
                    pairs.push((id, target));
                    changed = true;
                    continue;
                }

                if entry_dominates
                    && matches!(ty, Ty::S(_))
                    && desc_meta(host, id) == (None, DescFlags::NONE)
                {
                    let const_k = {
                        let Op::Phi(arms) = &host.module.values[id.index()].op else { unreachable!() };
                        let mut common_k: Option<u64> = None;
                        let mut ok = !arms.is_empty();
                        for &(_, raw_arm) in arms {
                            let arm = resolve(to, raw_arm);
                            if arm == id {
                                continue;
                            }
                            let Some(k) = bits_of(host, &mut |u| resolve(to, u), arm) else {
                                ok = false;
                                break;
                            };
                            match common_k {
                                None => common_k = Some(k),
                                Some(prev) if prev == k => {}
                                Some(_) => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if ok { common_k } else { None }
                    };
                    if let Some(k) = const_k {
                        let const_id = if let Some(&existing) = self.entry_consts.get(&(ty, k)) {
                            let target = resolve(to, existing);
                            (strictly_dominates(&self.dom, &self.def_block, target, bi)
                                && can_forward(host, pinned, id, target))
                            .then_some(target)
                        } else if !pinned.is_block(self.entry) {
                            let cid = alloc_value(
                                host,
                                Value { offset: self.entry_offset, ty, op: Op::Bits(k), guard: None },
                                SliceOwner::Shared,
                            );
                            to.push(cid);
                            self.def_block.push(self.entry);
                            self.new_entry_consts.push(cid);
                            self.entry_consts.insert((ty, k), cid);
                            can_forward(host, pinned, id, cid).then_some(cid)
                        } else {
                            None
                        };
                        if let Some(target) = const_id {
                            to[id.index()] = target;
                            pairs.push((id, target));
                            changed = true;
                            continue;
                        }
                    }
                }
            }

            let arms_key = {
                let Op::Phi(arms) = &host.module.values[id.index()].op else { unreachable!() };
                if arms.is_empty() {
                    continue;
                }
                PhiArmsKey::from_arms(id, arms, &mut |u| resolve(to, u), &mut self.scratch)
            };
            let (repr, flags) = desc_meta(host, id);
            let key: PhiCseKey = (arms_key, ty, owner(host, id), repr, flags);
            if let Some(&earlier) = self.phi_seen.get(&key) {
                if foldable && can_forward(host, pinned, id, earlier) {
                    to[id.index()] = earlier;
                    pairs.push((id, earlier));
                    changed = true;
                }
            } else if !pinned.is_twin(id) {
                self.phi_seen.insert(key, id);
            }
        }
        (phi_end, changed)
    }

    pub(super) fn finish(self, host: &mut HostModule) {
        if self.new_entry_consts.is_empty() {
            return;
        }
        let insert_at = entry_header_end(&host.module);
        host.module.blocks[self.entry]
            .instructions
            .splice(insert_at..insert_at, self.new_entry_consts);
    }
}
