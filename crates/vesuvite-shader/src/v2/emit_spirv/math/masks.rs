use super::super::super::cfg::Terminator;
use super::super::super::ir::{
    FxMap, FxSet, HostOp, MaskOp, Op, ScratchStoreKind, Ty, ValueId, Width,
};
use super::super::super::wave::dependence::LaneSet;
use super::super::types::{SCOPE_SUBGROUP, TypeKey, builtin, glsl, op};
use super::super::{Ctx, R, no};

impl Ctx<'_> {
    /// Ballot of a bool at guest width for one half (or the whole native wave).
    pub fn ballot(&mut self, b: u32) -> u32 {
        self.s.cap(super::super::types::cap::GROUP_NON_UNIFORM_BALLOT);
        let u4 = self.s.uvec(4);
        let scope = self.uc(SCOPE_SUBGROUP);
        let v = self.o(op::GROUP_NON_UNIFORM_BALLOT, u4, &[scope, b]);
        let u = self.s.u32();
        if self.m.guest == Width::W64 && self.plan.host().model != super::super::WaveModel::LanePairs {
            let u2 = self.s.uvec(2);
            let x = self.o(op::COMPOSITE_EXTRACT, u, &[v, 0]);
            let y = match self.guest_half_high() {
                Some(high) => {
                    let zero = self.uc(0);
                    let lo = self.sel(u, high, zero, x);
                    let hi = self.sel(u, high, x, zero);
                    let res = self.composite_construct(u2, vec![lo, hi]);
                    self.io.ballot_word.insert(res, x);
                    return res;
                }
                None if self.plan.host().width == Width::W32 => self.uc(0),
                None => self.o(op::COMPOSITE_EXTRACT, u, &[v, 1]),
            };
            self.composite_construct(u2, vec![x, y])
        } else {
            self.o(op::COMPOSITE_EXTRACT, u, &[v, 0])
        }
    }

    fn ballot_own_word(&mut self, b: u32) -> u32 {
        self.s.cap(super::super::types::cap::GROUP_NON_UNIFORM_BALLOT);
        let u4 = self.s.uvec(4);
        let scope = self.uc(SCOPE_SUBGROUP);
        let v = self.o(op::GROUP_NON_UNIFORM_BALLOT, u4, &[scope, b]);
        let u = self.s.u32();
        let x = self.o(op::COMPOSITE_EXTRACT, u, &[v, 0]);
        self.io.ballot_word.insert(x, x);
        x
    }

    fn ballot_pred_own_word_only(&mut self, pred: ValueId) -> bool {
        let two_half = self
            .plan
            .route()
            .exchange
            .as_ref()
            .is_none_or(|x| x.geometry.chunks == 2 && x.geometry.host_lanes == 32);
        if !two_half {
            return false;
        }
        if self.io.own_word_ballot_preds.is_none() {
            let m = self.m;
            let host = self.plan.host();
            let mut candidates: FxMap<ValueId, ValueId> = FxMap::default();
            for (i, v) in m.values.iter().enumerate() {
                if self.live[i]
                    && let Op::Mask(MaskOp::Ballot, args) = &v.op
                    && let &[p] = args.as_slice()
                {
                    candidates.insert(ValueId(i as u32), p);
                }
            }
            let mut bad_preds: FxSet<ValueId> = FxSet::default();
            let mut mark_bad = |u: ValueId| {
                if let Some(&p) = candidates.get(&u) {
                    bad_preds.insert(p);
                }
            };
            for (i, v) in m.values.iter().enumerate() {
                if !self.live[i] && v.ty != Ty::Effect {
                    continue;
                }
                if let Some(g) = v.guard {
                    mark_bad(g.0);
                }
                match &v.op {
                    Op::Host(HostOp::ScratchStore { kind: ScratchStoreKind::MaskWords { .. }, .. })
                    | Op::Host(HostOp::LaneBit { half: 0, .. })
                    | Op::Host(HostOp::SubgroupAny { .. })
                    | Op::Mask(MaskOp::LaneBit, _) => {}
                    _ => v.op.for_each_operand(|u| mark_bad(u)),
                }
            }
            for b in &m.blocks {
                mark_bad(b.exec.0);
                for e in b.terminator.edges() {
                    mark_bad(e.exec.0);
                }
                match &b.terminator {
                    Terminator::If { condition, .. } => mark_bad(*condition),
                    Terminator::Switch { selector, .. } => mark_bad(*selector),
                    _ => {}
                }
            }
            for a in host.anchors() {
                mark_bad(a);
            }
            for (&k, r) in &self.plan.route().pinned.reads {
                mark_bad(k);
                mark_bad(r.source);
                if let LaneSet::First(v) | LaneSet::Bit(v) = r.lanes {
                    mark_bad(v);
                }
            }
            for &k in self.plan.route().pinned.constants.keys() {
                mark_bad(k);
            }
            let mut own_only = FxSet::default();
            for p in candidates.into_values() {
                if !bad_preds.contains(&p) {
                    own_only.insert(p);
                }
            }
            self.io.own_word_ballot_preds = Some(own_only);
        }
        self.io.own_word_ballot_preds.as_ref().is_some_and(|s| s.contains(&pred))
    }

    pub(in crate::v2::emit_spirv) fn guest_half_high(&mut self) -> Option<u32> {
        if let Some(id) = self.io.guest_half_high {
            return Some(id);
        }
        let h = self.guest_half()?;
        let zero = self.uc(0);
        let id = self.pre_op(op::I_NOT_EQUAL, |c| c.s.bool(), &[h, zero]);
        self.io.guest_half_high = Some(id);
        Some(id)
    }

    pub(in crate::v2::emit_spirv) fn lane_bit_mask(&mut self) -> u32 {
        if let Some(id) = self.io.lane_bit_mask_0 {
            return id;
        }
        let sl = self.builtin_u32(builtin::SUBGROUP_LOCAL_INVOCATION_ID);
        let u = self.s.u32();
        let sh = if self.plan.host().width == Width::W32 {
            sl
        } else {
            let m31 = self.uc(31);
            self.pre_op(op::BITWISE_AND, |_| u, &[sl, m31])
        };
        let one = self.uc(1);
        let mask = self.pre_op(op::SHIFT_LEFT_LOGICAL, |_| u, &[one, sh]);
        self.io.lane_bit_mask_0 = Some(mask);
        mask
    }

    pub(in crate::v2::emit_spirv) fn guest_half(&mut self) -> Option<u32> {
        if let Some(id) = self.io.guest_half {
            return Some(id);
        }
        self.half_index_input()?;
        let p = self.logical_index_half(0);
        let u = self.s.u32();
        let (five, one) = (self.uc(5), self.uc(1));
        let w = self.pre_op(op::SHIFT_RIGHT_LOGICAL, |_| u, &[p, five]);
        let id = self.pre_op(op::BITWISE_AND, |_| u, &[w, one]);
        self.io.guest_half = Some(id);
        Some(id)
    }

    fn half_index_input(&mut self) -> Option<()> {
        let compute = matches!(self.m.stage, crate::HwStage::Cs | crate::HwStage::Ms);
        if !(matches!(
            self.plan.host().model,
            super::super::WaveModel::IndependentHalves | super::super::WaveModel::SplitExchange
        ) && compute)
        {
            return None;
        }
        if self.subgroup_logical() {
            self.builtin_u32(builtin::SUBGROUP_ID);
            self.builtin_u32(builtin::SUBGROUP_LOCAL_INVOCATION_ID);
        } else {
            self.builtin_u32(builtin::LOCAL_INVOCATION_INDEX);
        }
        Some(())
    }

    pub(in crate::v2::emit_spirv) fn require_native_masks(&self) -> R<()> {
        match self.plan.host().model {
            super::super::WaveModel::Native(_)
            | super::super::WaveModel::LanePairs
            | super::super::WaveModel::IndependentHalves
            | super::super::WaveModel::SplitExchange
            | super::super::WaveModel::LowHalfLaunched => Ok(()),
            super::super::WaveModel::WidthIndependent => Err(no("guest masks under a route without a guest-wide subgroup")),
            super::super::WaveModel::Threads => Err(no("guest masks under the thread route")),
        }
    }

    pub(super) fn entry_exec(&mut self) -> R<u32> {
        self.require_native_masks()?;
        if let Some(id) = self.io.entry_exec {
            return Ok(id);
        }
        let id = if self.plan.host().model == super::super::WaveModel::LanePairs {
            self.paired_entry_mask()
        } else {
            let b = if self.m.stage == crate::HwStage::Ps {
                let h = self.helper_invocation_pre();
                self.pre_op(op::LOGICAL_NOT, |c| c.s.bool(), &[h])
            } else {
                self.s.bc(true)
            };
            self.pre_ballot(b)
        };
        self.io.entry_exec = Some(id);
        Ok(id)
    }

    /// Mask of every lane that exists, read at entry where all of them are converged.
    pub(super) fn launch_mask(&mut self) -> R<u32> {
        self.require_native_masks()?;
        if let Some(id) = self.io.launch {
            return Ok(id);
        }
        let id = if self.plan.host().model == super::super::WaveModel::LanePairs {
            self.paired_entry_mask()
        } else {
            let b = self.s.bc(true);
            self.pre_ballot(b)
        };
        self.io.launch = Some(id);
        Ok(id)
    }

    fn paired_entry_mask(&mut self) -> u32 {
        let t = self.mask_ty();
        let lanes = self
            .m
            .workgroup_size
            .and_then(|s| s.into_iter().try_fold(1u32, u32::checked_mul))
            .unwrap_or(0);
        let rest = lanes % 64;
        let may_be_absent = [rest != 0 && rest < 32, rest != 0];
        if !may_be_absent[0] && !may_be_absent[1] {
            let all = self.uc(u32::MAX);
            return self.s.composite(t, &[all, all]);
        }
        // Preload builtins into `pre` before swapping `f` and `pre`.
        self.builtin_u32(builtin::LOCAL_INVOCATION_INDEX);
        self.builtin_u32(builtin::SUBGROUP_ID);
        self.builtin_u32(builtin::SUBGROUP_LOCAL_INVOCATION_ID);
        let words = [0u8, 1u8].map(|half| {
            if may_be_absent[usize::from(half)] {
                self.mem_in_pre(|c| {
                    let i = c.logical_index_half(half);
                    let k = c.uc(lanes);
                    let e = c.icmp(op::U_LESS_THAN, i, k);
                    c.ballot(e)
                })
            } else {
                self.uc(u32::MAX)
            }
        });
        self.mem_in_pre(|c| c.composite_construct(t, words.to_vec()))
    }

    fn pre_ballot(&mut self, b: u32) -> u32 {
        self.half_index_input();
        self.mem_in_pre(|c| c.ballot(b))
    }

    pub fn pre_op(&mut self, opcode: u16, ty: impl FnOnce(&mut Self) -> u32, args: &[u32]) -> u32 {
        let t = ty(self);
        let id = if self.mem.in_pre {
            self.f.op(&mut self.s, opcode, t, args)
        } else {
            self.pre.op(&mut self.s, opcode, t, args)
        };
        self.note_ty(id, t);
        id
    }

    pub fn lane_id_half(&mut self, half: u8) -> u32 {
        if half != 1
            && let Some(id) = self.io.lane_id_0
        {
            return id;
        }
        if self.plan.host().model == super::super::WaveModel::Threads {
            // `LocalInvocationIndex` alone numbers threads; Vulkan never ties a subgroup id to it.
            let (index, u) = (self.logical_index_half(0), self.s.u32());
            let lanes = self.uc(self.m.guest.lanes() - 1);
            let id = self.pre_op(op::BITWISE_AND, |_| u, &[index, lanes]);
            self.io.lane_id_0 = Some(id);
            return id;
        }
        let id = self.builtin_u32(builtin::SUBGROUP_LOCAL_INVOCATION_ID);
        if half == 1 {
            let k = self.uc(32);
            self.uop(op::I_ADD, id, k)
        } else if let Some(h) = self.guest_half() {
            let u = self.s.u32();
            let five = self.uc(5);
            let base = self.pre_op(op::SHIFT_LEFT_LOGICAL, |_| u, &[h, five]);
            let res = self.pre_op(op::BITWISE_OR, |_| u, &[id, base]);
            self.io.lane_id_0 = Some(res);
            res
        } else {
            id
        }
    }

    pub fn lane_bit_half(&mut self, mask: u32, half: u8) -> R<u32> {
        self.require_native_masks()?;
        let u = self.s.u32();
        let paired = self.plan.host().model == super::super::WaveModel::LanePairs;
        let word = match (self.m.guest, paired, half) {
            (Width::W32, _, _) => mask,
            (Width::W64, true, 0) => self
                .composite_elem(mask, u, 0)
                .unwrap_or_else(|| self.o(op::COMPOSITE_EXTRACT, u, &[mask, 0])),
            (Width::W64, _, 1) | (Width::W64, true, _) => self
                .composite_elem(mask, u, 1)
                .unwrap_or_else(|| self.o(op::COMPOSITE_EXTRACT, u, &[mask, 1])),
            (Width::W64, false, _) => {
                if let Some(high) = self.guest_half_high() {
                    if let Some(&raw) = self.io.ballot_word.get(&mask) {
                        raw
                    } else {
                        let lo = self
                            .composite_elem(mask, u, 0)
                            .unwrap_or_else(|| self.o(op::COMPOSITE_EXTRACT, u, &[mask, 0]));
                        let hi = self
                            .composite_elem(mask, u, 1)
                            .unwrap_or_else(|| self.o(op::COMPOSITE_EXTRACT, u, &[mask, 1]));
                        self.sel(u, high, hi, lo)
                    }
                } else if self.plan.host().width == Width::W32 {
                    self.composite_elem(mask, u, 0)
                        .unwrap_or_else(|| self.o(op::COMPOSITE_EXTRACT, u, &[mask, 0]))
                } else {
                    let lo = self
                        .composite_elem(mask, u, 0)
                        .unwrap_or_else(|| self.o(op::COMPOSITE_EXTRACT, u, &[mask, 0]));
                    let hi = self
                        .composite_elem(mask, u, 1)
                        .unwrap_or_else(|| self.o(op::COMPOSITE_EXTRACT, u, &[mask, 1]));
                    let sl = self.lane_id_half(half);
                    let k = self.uc(32);
                    let high = self.icmp(op::U_GREATER_THAN_EQUAL, sl, k);
                    self.sel(u, high, hi, lo)
                }
            }
        };
        let bit_mask = self.lane_bit_mask();
        let masked = self.uop(op::BITWISE_AND, word, bit_mask);
        let zero = self.uc(0);
        Ok(self.icmp(op::I_NOT_EQUAL, masked, zero))
    }

    /// The words of a mask, low first.
    pub(super) fn mask_words(&mut self, m: u32) -> Vec<u32> {
        if self.m.guest == Width::W32 {
            return vec![m];
        }
        let u = self.s.u32();
        let lo = self
            .composite_elem(m, u, 0)
            .unwrap_or_else(|| self.o(op::COMPOSITE_EXTRACT, u, &[m, 0]));
        let hi = self
            .composite_elem(m, u, 1)
            .unwrap_or_else(|| self.o(op::COMPOSITE_EXTRACT, u, &[m, 1]));
        vec![lo, hi]
    }

    fn mask_from(&mut self, w: &[u32]) -> u32 {
        if w.len() == 1 {
            return w[0];
        }
        let u2 = self.s.uvec(2);
        self.composite_construct(u2, w.to_vec())
    }

    pub(in crate::v2::emit_spirv) fn mask(&mut self, mop: MaskOp, a: &[ValueId]) -> R<u32> {
        self.mask_with_override(mop, a, None)
    }

    pub(in crate::v2::emit_spirv) fn mask_with_override(
        &mut self,
        mop: MaskOp,
        a: &[ValueId],
        override_arg: Option<(ValueId, u32)>,
    ) -> R<u32> {
        self.require_native_masks()?;
        let mt = self.mask_ty();
        let u = self.s.u32();
        let arg = |c: &mut Self, i: usize| match override_arg {
            Some((x, whole)) if x == a[i] => whole,
            _ => c.val(a[i]),
        };
        Ok(match mop {
            MaskOp::And | MaskOp::Or | MaskOp::Xor => {
                let o = match mop {
                    MaskOp::And => op::BITWISE_AND,
                    MaskOp::Or => op::BITWISE_OR,
                    _ => op::BITWISE_XOR,
                };
                let (x, y) = (arg(self, 0), arg(self, 1));
                self.bin(o, mt, x, y)
            }
            MaskOp::Not | MaskOp::AndN2 | MaskOp::OrN2 | MaskOp::Nand | MaskOp::Nor | MaskOp::Xnor => {
                let x = arg(self, 0);
                let y = if a.len() > 1 { Some(arg(self, 1)) } else { None };
                match mop {
                    MaskOp::Not => self.o(op::NOT, mt, &[x]),
                    MaskOp::AndN2 => {
                        let n = self.o(op::NOT, mt, &[y.unwrap_or(x)]);
                        self.bin(op::BITWISE_AND, mt, x, n)
                    }
                    MaskOp::OrN2 => {
                        let n = self.o(op::NOT, mt, &[y.unwrap_or(x)]);
                        self.bin(op::BITWISE_OR, mt, x, n)
                    }
                    MaskOp::Nand => {
                        let r = self.bin(op::BITWISE_AND, mt, x, y.unwrap_or(x));
                        self.o(op::NOT, mt, &[r])
                    }
                    MaskOp::Nor => {
                        let r = self.bin(op::BITWISE_OR, mt, x, y.unwrap_or(x));
                        self.o(op::NOT, mt, &[r])
                    }
                    _ => {
                        let r = self.bin(op::BITWISE_XOR, mt, x, y.unwrap_or(x));
                        self.o(op::NOT, mt, &[r])
                    }
                }
            }
            MaskOp::Wqm => {
                let x = arg(self, 0);
                let words = self.mask_words(x);
                let mut out = Vec::new();
                for w in words {
                    let (one, two, quads) = (self.uc(1), self.uc(2), self.uc(0x1111_1111));
                    let s1 = self.uop(op::SHIFT_RIGHT_LOGICAL, w, one);
                    let t = self.uop(op::BITWISE_OR, w, s1);
                    let s2 = self.uop(op::SHIFT_RIGHT_LOGICAL, t, two);
                    let t = self.uop(op::BITWISE_OR, t, s2);
                    let q = self.uop(op::BITWISE_AND, t, quads);
                    let fifteen = self.uc(15);
                    out.push(self.uop(op::I_MUL, q, fifteen));
                }
                self.mask_from(&out)
            }
            MaskOp::Any => {
                let x = arg(self, 0);
                self.mask_any(x)
            }
            MaskOp::LaneBit => {
                if self.plan.host().lowering_meta.predicates_lowered {
                    return Err(no("unlowered MaskOp::LaneBit"));
                }
                let x = arg(self, 0);
                self.lane_bit_half(x, 0)?
            }
            MaskOp::Count => {
                let x = arg(self, 0);
                let words = self.mask_words(x);
                let mut acc = None;
                for w in words {
                    let c = self.o(op::BIT_COUNT, u, &[w]);
                    acc = Some(match acc {
                        None => c,
                        Some(p) => self.uop(op::I_ADD, p, c),
                    });
                }
                acc.unwrap_or_else(|| self.uc(0))
            }
            MaskOp::FindLsb => {
                let x = arg(self, 0);
                let words = self.mask_words(x);
                let i = self.s.i32();
                let lo = self.g(glsl::FIND_I_LSB, i, &[words[0]]);
                let lo = self.bitcast(u, lo);
                if words.len() == 1 {
                    lo
                } else {
                    let hi = self.g(glsl::FIND_I_LSB, i, &[words[1]]);
                    let hi = self.bitcast(u, hi);
                    let k = self.uc(32);
                    let hi32 = self.uop(op::I_ADD, hi, k);
                    let (zero, m1) = (self.uc(0), self.uc(u32::MAX));
                    let lo_empty = self.icmp(op::I_EQUAL, words[0], zero);
                    let hi_empty = self.icmp(op::I_EQUAL, words[1], zero);
                    let hi_r = self.sel(u, hi_empty, m1, hi32);
                    self.sel(u, lo_empty, hi_r, lo)
                }
            }
            MaskOp::Ballot => {
                if self.plan.host().model == super::super::WaveModel::LanePairs {
                    return Err(no("unlowered MaskOp::Ballot under LanePairs"));
                }
                let b = self.val(a[0]);
                if self.m.guest == Width::W64
                    && self.guest_half_high().is_some()
                    && self.ballot_pred_own_word_only(a[0])
                {
                    self.ballot_own_word(b)
                } else {
                    self.ballot(b)
                }
            }
            MaskOp::ToBits => {
                let x = arg(self, 0);
                if self.m.guest == Width::W32 {
                    x
                } else {
                    let t = self.s.ty(TypeKey::Int(64, false));
                    self.bitcast(t, x)
                }
            }
            MaskOp::FromBits => {
                let x = arg(self, 0);
                if self.m.guest == Width::W32 {
                    x
                } else {
                    let u2 = self.s.uvec(2);
                    self.bitcast(u2, x)
                }
            }
            MaskOp::Half { high } => {
                let x = arg(self, 0);
                let words = self.mask_words(x);
                match (words.len(), high) {
                    (1, false) => words[0],
                    (1, true) => self.uc(0),
                    (_, h) => words[usize::from(h)],
                }
            }
            MaskOp::Mbcnt { high } => {
                let x = arg(self, 0);
                let acc = arg(self, 1);
                let words = self.mask_words(x);
                let lane = self.lane_id_half(0);
                let word = if high {
                    if words.len() == 1 { self.uc(0) } else { words[1] }
                } else {
                    words[0]
                };
                let (c32, one, all) = (self.uc(32), self.uc(1), self.uc(u32::MAX));
                let rel = if high { self.uop(op::I_SUB, lane, c32) } else { lane };
                let above = self.icmp(op::U_GREATER_THAN_EQUAL, rel, c32);
                let sh = self.uop(op::SHIFT_LEFT_LOGICAL, one, rel);
                let m = self.uop(op::I_SUB, sh, one);
                let m = self.sel(u, above, all, m);
                let m = if high {
                    let (zero, below) = (self.uc(0), self.icmp(op::U_LESS_THAN, lane, c32));
                    self.sel(u, below, zero, m)
                } else {
                    m
                };
                let bits = self.uop(op::BITWISE_AND, word, m);
                let c = self.o(op::BIT_COUNT, u, &[bits]);
                if self.literal(acc) == Some(0) { c } else { self.uop(op::I_ADD, c, acc) }
            }
            MaskOp::Launch => self.launch_mask()?,
            MaskOp::Helpers => {
                if self.m.stage != crate::HwStage::Ps {
                    self.constant(Ty::Mask, 0)?
                } else {
                    let h = self.helper_invocation_pre();
                    self.pre_ballot(h)
                }
            }
        })
    }

    // ---- lanes
}
