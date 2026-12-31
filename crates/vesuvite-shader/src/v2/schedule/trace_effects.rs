use super::predicates::{guest_in, lane_bool_shared, lowered_guard, pair_shared, predicate_parts};
use super::trace::EmissionTrace;
use super::trace_tables::{
    CasLoop, I_EQUAL, Kind, OUTPUT, Operand, Progress, SHIFT_RIGHT_LOGICAL, SUBGROUP, Seen,
    atomic_opcode, export_word_sharing, footprint_gather, image_opcodes, word_groups,
};
use super::trace_words::WordAddress;
use super::{Action, EffectBinding, EffectKind, Step, TraceRule};
use crate::HwStage;
use crate::v2::cfg::{BlockId, Dominance, Terminator};
use crate::v2::ir::{Address, DescKind, ImageOp, IoOp, MemAccess, MemOp, MemSpace, Op, Ty, ValueId};
use crate::v2::wave::dependence::address_operands;
use crate::v2::wave::lower::SliceOwner;
use crate::v2::wave::pairs::PairPlan;

impl<'a> EmissionTrace<'a> {
    pub(super) fn slice_owner(&self, v: ValueId) -> Option<SliceOwner> {
        self.half_origin.get(v.index()).map(|o| o.owner)
    }

    pub(super) fn paired_access(&self, step: &Step) -> bool {
        self.pairs.is_some()
            && matches!(self.slice_owner(step.value), Some(SliceOwner::Slice(_)))
            && matches!(step.action, Action::Load | Action::Store | Action::Atomic | Action::Export)
    }

    pub(super) fn is_lowered_mesh_export(&self, v: ValueId) -> bool {
        matches!(
            &self.module.values[v.index()].op,
            Op::Io(io) if matches!(io.op, IoOp::Export { slot: Some(_), .. })
        )
    }
    /// Match one traced memory instruction against the next element of a paired binding, gated or not.
    pub(super) fn access(&mut self, seen: Seen) -> bool {
        if let Some(d) = &mut self.open {
            let Some(progress) = d.binding.as_mut() else {
                return true;
            };
            if !progress.take(seen) {
                return true;
            }
            let (step, predicate, b) = (self.steps[d.step], d.claim.predicate, progress.binding);
            let elements = progress.complete().then(|| std::mem::take(&mut progress.seen));
            if !self.check(TraceRule::OperandBinding, |t| t.reads_own_half(&step)) {
                return false;
            }
            let Some(seen) = elements else {
                return true;
            };
            let ok = self.check_binding(&step, Some(predicate), b, &seen);
            if let Some(p) = self.open.as_mut().and_then(|d| d.binding.as_mut()) {
                p.seen = seen;
            }
            return ok;
        }
        if let Some(progress) = &mut self.loose {
            if !progress.take(seen) {
                return true;
            }
            let (step, complete) = (progress.binding.step, progress.complete());
            if !self.check(TraceRule::OperandBinding, |t| t.reads_own_half(&step)) {
                return false;
            }
            if !complete {
                return true;
            }
            let progress = self.loose.take().expect("loose binding");
            return self.finish_ungated(progress);
        }
        let Some(&b) = self.bindings.peek().filter(|b| b.predicate == 0 && b.element(0, &seen)) else {
            return true;
        };
        self.bindings.next();
        let mut progress = Progress::new(b);
        progress.take(seen);
        if !self.check(TraceRule::OperandBinding, |t| t.reads_own_half(&b.step)) {
            return false;
        }
        if progress.complete() {
            self.finish_ungated(progress)
        } else {
            self.loose = Some(progress);
            true
        }
    }

    pub(super) fn finish_ungated(&mut self, progress: Progress<'a>) -> bool {
        let step = progress.binding.step;
        let Some(at) = self.find(&step) else {
            return false;
        };
        self.paired_access(&step)
            && !self.needs_guard(&step)
            && self.check_binding(&step, None, progress.binding, &progress.seen)
            && self.ungated.insert(at)
    }

    /// Types, semantic leaves and per-half identity of one paired access's predicate, addresses and data.
    pub(super) fn check_binding(&mut self, step: &Step, predicate: Option<u32>, b: &EffectBinding, seen: &[Seen]) -> bool {
        self.check(TraceRule::PairedBinding, |t| t.binding_holds(step, predicate, b, seen))
    }

    pub(super) fn binding_holds(&mut self, step: &Step, predicate: Option<u32>, b: &EffectBinding, seen: &[Seen]) -> bool {
        let Some(pairs) = self.pairs else {
            return false;
        };
        let Some(owner) = self.slice_owner(step.value) else {
            return false;
        };
        let m = self.module;
        let half_origin = self.half_origin;
        let shared = |x: &ValueId| pair_shared(pairs, half_origin, *x);
        if predicate.is_some_and(|p| !self.check_predicate(step, p)) {
            return false;
        }
        let a = match &m.values[step.value.index()].op {
            Op::Mem(a) => a,
            Op::Io(io) => {
                let IoOp::Export { data, .. } = &io.op else {
                    return false;
                };
                let data_shared = export_word_sharing(data, b.words.len(), |d| shared(&d));
                return m.stage == HwStage::Ms
                    && b.kind == EffectKind::Export
                    && step.action == Action::Export
                    && self.check_export(step, &b.words, &data_shared);
            }
            _ => return false,
        };
        let address_shared = address_operands(a).iter().all(shared);
        let typed = a.format.is_some()
            || a.descriptor
                .is_some_and(|d| m.values[d.index()].ty == Ty::Desc(DescKind::TypedBuffer));
        let image = a.space == MemSpace::Image || typed;
        match (b.kind, step.action) {
            (EffectKind::Load, Action::Load) | (EffectKind::Store, Action::Store)
                if !image && matches!(a.op, MemOp::Load | MemOp::Store) && !guest_in(pairs, self.half_origin, step.value, PairPlan::joint) =>
            {
                let (ty, data) = match (b.kind, a.data.as_slice()) {
                    (EffectKind::Load, _) => match a.result {
                        Some(ty) => (ty, step.value),
                        None => return false,
                    },
                    (_, [d]) => (m.values[d.index()].ty, *d),
                    _ => return false,
                };
                self.check_words(step, &b.words, a, ty, data, shared(&data), address_shared)
            }
            (EffectKind::Atomic { op }, Action::Atomic) => {
                let MemOp::Atomic { op: aop, .. } = a.op else {
                    return false;
                };
                // Data is `[source, comparand]`; each half's source and comparand keep their own sharing.
                let data_shared = [0, 1].map(|k| a.data.as_slice().get(k).is_none_or(shared));
                op == atomic_opcode(aop)
                    && !guest_in(pairs, self.half_origin, step.value, PairPlan::joint)
                    && self.check_atomic(step, &b.words, seen, shared(&step.value), data_shared, address_shared)
            }
            (EffectKind::Atomic { op: 227 }, Action::Load)
                if image
                    && matches!(a.op, MemOp::Image(ImageOp::Load { mip: false }))
                    && !guest_in(pairs, self.half_origin, step.value, PairPlan::joint) =>
            {
                self.check_atomic(step, &b.words, seen, shared(&step.value), [false, false], address_shared)
            }
            (EffectKind::Atomic { op: 228 }, Action::Store)
                if image
                    && matches!(a.op, MemOp::Image(ImageOp::Store { mip: false }))
                    && !guest_in(pairs, self.half_origin, step.value, PairPlan::joint) =>
            {
                let &[d] = a.data.as_slice() else {
                    return false;
                };
                self.check_atomic(step, &b.words, seen, shared(&d), [shared(&d), false], address_shared)
            }
            (EffectKind::SubwordStore { pointer, keep, placed }, Action::Store)
                if !image && a.op == MemOp::Store && !guest_in(pairs, self.half_origin, step.value, PairPlan::joint) =>
            {
                let &[d] = a.data.as_slice() else {
                    return false;
                };
                (m.values[d.index()].ty.bits() == Some(16) || a.flags.byte)
                    && b.words.is_empty()
                    && self.check_subword(step, seen, [pointer, keep, placed], address_shared, address_shared && shared(&d))
            }
            (EffectKind::Ray { result, .. }, Action::Load) if a.op == MemOp::Bvh => {
                let &[Seen::Call { args, .. }] = seen else {
                    return false;
                };
                // Each argument mixes ray parts, so a constant one is the same in both halves whatever the others are.
                let constant = |c: &Self, x: u32| c.value(x).is_some_and(|v| v.2.is_some());
                b.words.is_empty()
                    && self.value(result).is_some()
                    && args.iter().enumerate().all(|(k, &x)| {
                        let shared = address_shared || constant(self, x);
                        self.bind_root(step, Operand::Address(step.value, k as u8), x, shared)
                    })
                    && self.bind_root(step, Operand::Word(step.value, 0), result, shared(&step.value))
            }
            (EffectKind::Image { op, image: handle, coord, texel }, Action::Load | Action::Store) if image => {
                let data_shared = match (step.action, a.data.as_slice()) {
                    (Action::Store, [d]) => shared(d),
                    (Action::Store, _) => return false,
                    _ => shared(&step.value),
                };
                let descriptor_shared = handle_shared(a, shared);
                let coord_shared = match coord {
                    0 => descriptor_shared,
                    _ => image_coord_shared(a, shared) || self.value(coord).is_some_and(|v| v.2.is_some()),
                };
                image_opcodes(a, typed).contains(&op)
                    && b.words.is_empty()
                    && self.value(handle).is_some()
                    && (coord != 0 || matches!(op, 104 | 106 | 107))
                    && (coord == 0 || self.value(coord).is_some())
                    && self.bind_root(step, Operand::Address(step.value, 0), if coord == 0 { handle } else { coord }, coord_shared)
                    && self.bind_root(step, Operand::Address(step.value, 1), handle, descriptor_shared)
                    && self.bind_root(step, Operand::Word(step.value, 0), texel, data_shared)
            }
            (EffectKind::ImageFootprint { image: handle, fetches, result }, Action::Load) if image => {
                let descriptor_shared = handle_shared(a, shared);
                // Fetch 0's coordinate is address group 0 like a single image instruction's; the handle stays group 1.
                let group = |k: usize| if k == 0 { 0 } else { k as u8 + 1 };
                footprint_gather(a)
                    && b.words.is_empty()
                    && seen.len() == fetches.len()
                    && fetches.iter().all(|&(coord, texel)| self.value(coord).is_some() && self.value(texel).is_some())
                    && self.bind_root(step, Operand::Address(step.value, 1), handle, descriptor_shared)
                    && fetches
                        .iter()
                        .enumerate()
                        .all(|(k, &(coord, _))| self.bind_root(step, Operand::Address(step.value, group(k)), coord, address_shared))
                    && self.value(result).is_none()
                    && self.gathered.insert(result, (owner, step.value, shared(&step.value))).is_none()
            }
            _ => false,
        }
    }

    /// One half's effect predicate: a bool, constant true when nothing gates the half, crossing halves only when proven equal.
    pub(super) fn check_predicate(&mut self, step: &Step, predicate: u32) -> bool {
        self.check(TraceRule::Predicate, |t| t.predicate_holds(step, predicate))
    }

    pub(super) fn predicate_holds(&mut self, step: &Step, predicate: u32) -> bool {
        let Some(pairs) = self.pairs else {
            return false;
        };
        let Some(owner) = self.slice_owner(step.value) else {
            return false;
        };
        let m = self.module;
        let half_origin = self.half_origin;
        let shared = |x: &ValueId| pair_shared(pairs, half_origin, *x);
        let Some((bt, root, pbits)) = self.value(predicate) else {
            return false;
        };
        let v = &m.values[step.value.index()];
        let (ungated, pred_shared) = if self.predicates_lowered
            && !v.op.traits().wave_level
            && matches!(v.op, Op::Mem(_) | Op::Io(_))
        {
            let guard = match &v.op {
                Op::Mem(a) => a.guard,
                Op::Io(io) => io.guard,
                _ => None,
            }
            .and_then(|g| lowered_guard(m, g));
            let guard_shared = |g: ValueId| {
                if matches!(m.values[g.index()].op, Op::Bits(_)) {
                    true
                } else if !self.half_origin.is_empty() {
                    self.half_origin.get(g.index()).is_some_and(|o| o.owner == SliceOwner::Shared)
                } else {
                    shared(&g)
                }
            };
            (guard.is_none(), guard.is_none_or(guard_shared))
        } else {
            let (masks, guard) = predicate_parts(m, step.value);
            let ungated = masks.is_empty() && guard.is_none();
            let pred_shared = masks.iter().all(|&x| lane_bool_shared(m, x, |c| shared(&c)))
                && guard.as_ref().is_none_or(shared);
            (ungated, pred_shared)
        };
        self.kind(bt) == Some(Kind::Bool)
            && (!ungated || pbits == Some(1))
            && self.made_for(step, self.made_of.of(predicate))
            && self.bind_operand(owner, Operand::Predicate(step.value), root, pred_shared)
    }

    /// The recorded `op` instruction defining `id`, as its `N` operands.
    pub(super) fn collective_args<const N: usize>(&self, id: u32, op: u16) -> Option<[u32; N]> {
        match self.collective.get(&id) {
            Some((o, a)) if *o == op => (*a).try_into().ok(),
            _ => None,
        }
    }

    pub(super) fn subgroup(&self, scope: u32) -> bool {
        self.value(scope).and_then(|v| v.2) == Some(u64::from(SUBGROUP))
    }

    /// The CAS loop leaves from its body exactly when the CAS returned `old`, and otherwise retries with what it returned.
    pub(super) fn cas_exits(&self, c: CasLoop) -> bool {
        let Some(&[done, exit, retry]) = self.conditions.get(&c.body) else {
            return false;
        };
        self.value(c.seen).is_some_and(|v| v.1 == c.got)
            && (exit, retry) == (c.merge, c.cont)
            && self.collective_args(done, I_EQUAL) == Some([c.got, c.old])
    }

    /// `key` is the LDS dword `(base + offset) >> 2` of an address register `base`: `base`.
    pub(super) fn lds_dword(&self, key: u32, offset: u64) -> Option<u32> {
        self.lds_key(key, offset, 2)
    }

    /// `key` is `(base + offset) >> shift` of an address register `base`: `base`.
    pub(super) fn lds_key(&self, key: u32, offset: u64, shift: u32) -> Option<u32> {
        let [byte, k] = self.collective_args(key, SHIFT_RIGHT_LOGICAL)?;
        if self.value(k)?.2 != Some(u64::from(shift)) {
            return None;
        }
        self.lds_byte(byte, offset)
    }

    /// `byte` is `base + offset` of an address register `base` (`base` itself at offset 0): `base`.
    pub(super) fn lds_byte(&self, byte: u32, offset: u64) -> Option<u32> {
        if offset == 0 {
            return Some(byte);
        }
        match self.addressing.get(&byte) {
            Some((128, a)) => match *a {
                &[base, k] if self.value(k)?.2 == Some(offset) => Some(base),
                _ => None,
            },
            _ => None,
        }
    }

    /// Verify every lowered mesh export's IR `If(active)` branch condition matches its slice predicate.
    pub(super) fn check_lowered_mesh_exports(&mut self) -> bool {
        if !self.has_lowered_mesh_exports {
            return true;
        }
        let m = self.module;
        let half_origin = self.half_origin;
        let dom = Dominance::forward(m);
        let mut exports: Vec<(ValueId, u8, BlockId)> = Vec::new();
        for (bi, b) in m.blocks.iter().enumerate() {
            for &id in &b.instructions {
                if self.is_lowered_mesh_export(id) {
                    let Some(SliceOwner::Slice(half)) = self.slice_owner(id) else {
                        return false;
                    };
                    exports.push((id, half, BlockId(bi)));
                }
            }
        }
        for (effect, half, eb) in exports {
            if eb == m.entry {
                return false;
            }
            let Some(&eb_lbl) = self.labels.get(&eb) else {
                return false;
            };
            let mut has_pred = false;
            for (bi, b) in m.blocks.iter().enumerate() {
                if !dom.reachable(bi) || !b.terminator.edges().any(|e| e.to == eb) {
                    continue;
                }
                has_pred = true;
                let Terminator::If { condition: active, yes, no } = b.terminator else {
                    return false;
                };
                if yes.to != eb || no.to == eb {
                    return false;
                }
                let pre = BlockId(bi);
                let Some(&[c, y, _]) = self.ir_branches.get(&pre) else {
                    return false;
                };
                let Some(&want) = self.val_ids.get(&active) else {
                    return false;
                };
                let (Some((bt, root, _)), Some((_, want_root, _))) = (self.value(c), self.value(want)) else {
                    return false;
                };
                if y != eb_lbl || self.kind(bt) != Some(Kind::Bool) || root != want_root {
                    return false;
                }
                let shared = matches!(m.values[active.index()].op, Op::Bits(_))
                    || half_origin.get(active.index()).is_some_and(|o| o.owner == SliceOwner::Shared);
                if !self.bind_operand(SliceOwner::Slice(half), Operand::Predicate(effect), root, shared) {
                    return false;
                }
            }
            if !has_pred {
                return false;
            }
        }
        true
    }

    /// Every store lands in one `Output` array element whose index is this half's own slot root; values keep their halves.
    pub(super) fn check_export(&mut self, step: &Step, words: &[(u32, u32)], data_shared: &[bool]) -> bool {
        let Some(owner) = self.slice_owner(step.value) else {
            return false;
        };
        if data_shared.len() != words.len() {
            return false;
        }
        let mut slot = None;
        for (k, (&(pointer, value), &data_shared)) in words.iter().zip(data_shared).enumerate() {
            let (Some((pt, _, _)), Some((vt, root, _))) = (self.value(pointer), self.value(value)) else {
                return false;
            };
            let Some((65, chain)) = self.addressing.get(&pointer) else {
                return false;
            };
            let (&[var, index, ..], Some(Kind::Pointer { storage: OUTPUT, pointee })) = (*chain, self.kind(pt)) else {
                return false;
            };
            if pointee != vt
                || self.storage(var) != Some(OUTPUT)
                || *slot.get_or_insert(index) != index
                || !self.bind_operand(owner, Operand::Word(step.value, k as u32), root, data_shared)
            {
                return false;
            }
        }
        slot.is_some_and(|s| self.bind_root(step, Operand::Address(step.value, 0), s, false))
    }

    pub(super) fn bind_root(&mut self, step: &Step, operand: Operand, id: u32, shared: bool) -> bool {
        let Some(owner) = self.slice_owner(step.value) else {
            return false;
        };
        match self.value(id) {
            Some((_, root, _)) => self.bind_operand(owner, operand, root, shared),
            None => false,
        }
    }

    /// The trace's only per-half root check: `root` stays in one half unless every operand it feeds is pair-shared.
    pub(super) fn bind_operand(&mut self, owner: SliceOwner, operand: Operand, root: u32, shared: bool) -> bool {
        self.check(TraceRule::OperandBinding, |t| t.operands.bind(owner, operand, root, shared))
    }

    /// Dword `k` of each group is one `u32` word at the group's first pointer plus `k` (a load's past its first may
    /// redirect, `WordFacts::word_at`), holding the data's dword.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_words(
        &mut self,
        step: &Step,
        words: &[(u32, u32)],
        a: &MemAccess,
        ty: Ty,
        data: ValueId,
        data_shared: bool,
        address_shared: bool,
    ) -> bool {
        let Some(owner) = self.slice_owner(step.value) else {
            return false;
        };
        let Some(groups) = word_groups(a, ty) else {
            return false;
        };
        if groups.iter().sum::<u32>() as usize != words.len() {
            return false;
        }
        let constant = match self.module.values[data.index()].op {
            Op::Bits(c) if step.action == Action::Store => Some(c),
            _ => None,
        };
        let single = words.len() == 1;
        let mut at = 0usize;
        for (group, &n) in groups.iter().enumerate() {
            let first = words[at].0;
            if !self.bind_root(step, Operand::Address(step.value, group as u8), first, address_shared) {
                return false;
            }
            for k in 0..u64::from(n) {
                let (pointer, value) = words[at];
                let (Some((pt, _, _)), Some((vt, root, bits))) = (self.value(pointer), self.value(value)) else {
                    return false;
                };
                if !matches!(self.kind(pt), Some(Kind::Pointer { pointee, .. }) if pointee == vt)
                    || self.kind(vt) != Some(Kind::Word)
                {
                    return false;
                }
                let Some(word) = self.facts().word_at(first, pointer, k, step.action == Action::Load) else {
                    return false;
                };
                if let Some(c) = constant {
                    let want = c.checked_shr(32 * at as u32).unwrap_or(0) & 0xFFFF_FFFF;
                    if (single && bits != Some(want)) || bits.is_some_and(|b| b != want) {
                        return false;
                    }
                }
                if !self.bind_operand(owner, Operand::Word(step.value, at as u32), root, data_shared) {
                    return false;
                }
                if !matches!(word, WordAddress::Direct | WordAddress::Sentinel) {
                    self.redirects.push((value, word));
                }
                at += 1;
            }
        }
        true
    }

    /// One atomic on a pointer to its result type, relaxed, at the scope of the pointer's storage.
    pub(super) fn check_atomic(
        &mut self,
        step: &Step,
        words: &[(u32, u32)],
        seen: &[Seen],
        result_shared: bool,
        [value_shared, comparator_shared]: [bool; 2],
        address_shared: bool,
    ) -> bool {
        let (&[(pointer, result)], &[Seen::Atomic { scope, semantics, value, comparator, .. }]) = (words, seen) else {
            return false;
        };
        self.relaxed_atomic(pointer, result, scope, semantics)
            && self.bind_root(step, Operand::Address(step.value, 0), pointer, address_shared)
            && self.bind_root(step, Operand::Word(step.value, 0), result, result_shared)
            && value.is_none_or(|v| self.bind_root(step, Operand::Word(step.value, 1), v, value_shared))
            && comparator.is_none_or(|c| self.bind_root(step, Operand::Word(step.value, 2), c, comparator_shared))
    }

    /// Both atomics are relaxed word atomics at the pointer's storage scope; `keep` derives from the address alone.
    pub(super) fn check_subword(
        &mut self,
        step: &Step,
        seen: &[Seen],
        [pointer, keep, placed]: [u32; 3],
        address_shared: bool,
        data_shared: bool,
    ) -> bool {
        let word = |c: &Self, id: u32| c.value(id).is_some_and(|v| c.kind(v.0) == Some(Kind::Word));
        let relaxed = |s: &Seen| match *s {
            Seen::Atomic { pointer: p, result, scope, semantics, .. } => {
                p == pointer && word(self, result) && self.relaxed_atomic(pointer, result, scope, semantics)
            }
            _ => false,
        };
        seen.len() == 2
            && seen.iter().all(relaxed)
            && word(self, keep)
            && word(self, placed)
            && self.bind_root(step, Operand::Address(step.value, 0), pointer, address_shared)
            && self.bind_root(step, Operand::Address(step.value, 1), keep, address_shared)
            && self.bind_root(step, Operand::Word(step.value, 0), placed, data_shared)
    }

    /// An atomic on a pointer to its result type, relaxed, at the scope of the pointer's storage.
    pub(super) fn relaxed_atomic(&self, pointer: u32, result: u32, scope: u32, semantics: [u32; 2]) -> bool {
        let (Some((pt, _, _)), Some((rt, _, _))) = (self.value(pointer), self.value(result)) else {
            return false;
        };
        let want = match self.storage(pointer) {
            Some(4 | 7) => 2,
            Some(_) => 1,
            None => return false,
        };
        let bits = |id: u32| self.value(id).and_then(|v| v.2);
        matches!(self.kind(pt), Some(Kind::Pointer { pointee, .. }) if pointee == rt)
            && bits(scope) == Some(want)
            && semantics.iter().all(|&s| bits(s) == Some(0))
    }
}

/// Whether the sampler/image handle's operands are equal in both halves.
pub(super) fn handle_shared(a: &MemAccess, shared: impl Fn(&ValueId) -> bool) -> bool {
    a.descriptor.iter().chain(&a.sampler).all(shared)
}

/// Whether one image instruction's coordinate id is equal in both halves: its coords alone, unless a dynamic texel
/// offset shifts them by the image's size at the sampled level, which reads every other address operand and the handle.
pub(super) fn image_coord_shared(a: &MemAccess, shared: impl Fn(&ValueId) -> bool + Copy) -> bool {
    match &a.address {
        Address::Image { coords, offset: None, .. } => coords.iter().all(shared),
        _ => address_operands(a).iter().all(shared),
    }
}

/// The pointer a store, memory copy or atomic writes through.
pub(super) fn written_pointer(op: u16, args: &[u32]) -> Option<u32> {
    match (op, args) {
        (62 | 63 | 64 | 228, [p, ..]) => Some(*p),
        (229..=242 | 5614 | 5615 | 6035, [_, _, p, ..]) => Some(*p),
        _ => None,
    }
}
