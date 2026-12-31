use super::trace::EmissionTrace;
use super::trace_tables::{Kind, WORKGROUP, terminator};
use crate::v2::ir::FxSet;

/// Where an entry is in its cooperative guest LDS zero-init prologue (`memory::lds_zero_init_prologue`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum LdsInitPhase {
    Entry,
    Select,
    SelectBody { body: u32, ptr: Option<u32>, stored: bool },
    LoopHdr { entry_hdr: u32, hdr: u32, idx: Option<u32>, next: Option<u32>, cont: Option<u32>, cond: Option<u32>, merged: bool },
    LoopBody { hdr: u32, idx: u32, next: u32, cont: u32, body: u32, ptr: Option<u32>, stored: bool },
    LoopCont { hdr: u32, idx: u32, next: u32, cont: u32, stepped: bool },
    MergeWait,
    AtMerge,
    Done,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct LdsInit {
    pub(super) var: u32,
    pub(super) merge: u32,
    pub(super) words: u32,
    pub(super) wg_size: u32,
    pub(super) declared: bool,
    pub(super) select_conds: FxSet<u32>,
    pub(super) phase: LdsInitPhase,
}

/// Where a quad-masked pixel entry is in its prologue (`interface::quad_mask_prologue`), ahead of every step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Quad {
    /// Entry loads and the quad-bit test: no effect, no control flow, no step.
    Test,
    Select { merge: u32 },
    Body { body: u32, merge: u32 },
    Demote { merge: u32 },
    Leave { merge: u32 },
    Join { merge: u32 },
    Done,
}

impl<'a> EmissionTrace<'a> {
    /// `OpVariable` of the guest LDS array: `Workgroup` storage of `u32[words]`.
    pub(super) fn lds_declaration(&mut self, args: &[u32]) -> bool {
        let Some((words, ty)) = self.lds_init.as_ref().and_then(|l| match args {
            &[ty, _, WORKGROUP] | &[ty, _, WORKGROUP, _] => Some((l.words, ty)),
            _ => None,
        }) else {
            return false;
        };
        let Some(Kind::Pointer { storage: WORKGROUP, pointee }) = self.kind(ty) else {
            return false;
        };
        let Some(&(element, length)) = self.arrays.get(&pointee) else {
            return false;
        };
        let ok = self.kind(element) == Some(Kind::Word) && self.value(length).and_then(|v| v.2) == Some(u64::from(words));
        if ok && let Some(l) = self.lds_init.as_mut() {
            l.declared = true;
        }
        ok
    }

    /// Cooperative guest LDS zero-init prologue: proves every dword `0..words` is zeroed by `tid + k * wg_size` before the barrier.
    pub(super) fn lds_init_step(&mut self, op: u16, args: &[u32]) -> bool {
        let Some(var) = self.lds_init.as_ref().map(|l| l.var) else {
            return false;
        };
        if (op == 61 || op == 65) && args.get(2).is_some_and(|&p| self.base_variable(p) == var) && matches!(self.lds_init.as_ref().map(|l| &l.phase), Some(LdsInitPhase::Entry)) {
            return false;
        }
        let phase = self.lds_init.as_ref().expect("lds_init").phase.clone();
        match phase {
            LdsInitPhase::Done | LdsInitPhase::MergeWait => false,
            LdsInitPhase::AtMerge => {
                let (224, &[execution, memory, semantics]) = (op, args) else {
                    return false;
                };
                if !self.workgroup_barrier(execution, memory, semantics) {
                    return false;
                }
                self.lds_init.as_mut().expect("lds_init").phase = LdsInitPhase::Done;
                true
            }
            LdsInitPhase::Entry => {
                let (words, wg_size, merge) = {
                    let l = self.lds_init.as_ref().expect("lds_init");
                    (l.words, l.wg_size, l.merge)
                };
                match (op, args) {
                    (176, &[_, id, a, b]) if words <= wg_size => {
                        if self.value(b).and_then(|v| v.2) == Some(u64::from(words)) && self.invocations.contains(a) {
                            self.lds_init.as_mut().expect("lds_init").select_conds.insert(id);
                        }
                        true
                    }
                    (247, &[m, 0]) if words <= wg_size && m == merge => {
                        self.lds_init.as_mut().expect("lds_init").phase = LdsInitPhase::Select;
                        true
                    }
                    (249, &[hdr]) if words > wg_size && hdr != merge => {
                        if self.invocations.is_empty() {
                            return false;
                        }
                        self.lds_init.as_mut().expect("lds_init").phase = LdsInitPhase::LoopHdr {
                            entry_hdr: self.current,
                            hdr,
                            idx: None,
                            next: None,
                            cont: None,
                            cond: None,
                            merged: false,
                        };
                        true
                    }
                    (246 | 247 | 249..=251, _) => false,
                    _ => !terminator(op) && !self.effect(op, args) && !matches!(op, 224 | 225),
                }
            }
            LdsInitPhase::Select => {
                let merge = self.lds_init.as_ref().expect("lds_init").merge;
                let (250, &[cond, body, m]) = (op, args) else {
                    return false;
                };
                let l = self.lds_init.as_mut().expect("lds_init");
                if m != merge || body == merge || !l.select_conds.contains(&cond) {
                    return false;
                }
                l.phase = LdsInitPhase::SelectBody { body, ptr: None, stored: false };
                true
            }
            LdsInitPhase::SelectBody { body, ptr, stored } => {
                let merge = self.lds_init.as_ref().expect("lds_init").merge;
                match (op, args) {
                    (65, &[_, id, base, idx]) if base == var && self.invocations.contains(idx) => {
                        self.lds_init.as_mut().expect("lds_init").phase = LdsInitPhase::SelectBody { body, ptr: Some(id), stored };
                        true
                    }
                    (62, &[p, val]) if ptr == Some(p) && self.value(val).and_then(|v| v.2) == Some(0) => {
                        self.lds_init.as_mut().expect("lds_init").phase = LdsInitPhase::SelectBody { body, ptr, stored: true };
                        true
                    }
                    (249, &[m]) if m == merge && stored => {
                        self.lds_init.as_mut().expect("lds_init").phase = LdsInitPhase::MergeWait;
                        true
                    }
                    _ => false,
                }
            }
            LdsInitPhase::LoopHdr { entry_hdr, hdr, idx, next, cont, cond, merged } => {
                let (words, merge) = {
                    let l = self.lds_init.as_ref().expect("lds_init");
                    (l.words, l.merge)
                };
                match (op, args) {
                    (245, &[_, id, a, b, c, d]) if idx.is_none() => {
                        let tids = &self.invocations;
                        let pair = if tids.contains(a) && b == entry_hdr {
                            Some((c, d))
                        } else if tids.contains(c) && d == entry_hdr {
                            Some((a, b))
                        } else {
                            None
                        };
                        let Some((n, ct)) = pair.filter(|&(_, ct)| ct != hdr && ct != merge) else {
                            return false;
                        };
                        self.lds_init.as_mut().expect("lds_init").phase = LdsInitPhase::LoopHdr {
                            entry_hdr,
                            hdr,
                            idx: Some(id),
                            next: Some(n),
                            cont: Some(ct),
                            cond,
                            merged,
                        };
                        true
                    }
                    (176, &[_, id, a, b])
                        if idx == Some(a) && self.value(b).and_then(|v| v.2) == Some(u64::from(words)) =>
                    {
                        self.lds_init.as_mut().expect("lds_init").phase = LdsInitPhase::LoopHdr {
                            entry_hdr,
                            hdr,
                            idx,
                            next,
                            cont,
                            cond: Some(id),
                            merged,
                        };
                        true
                    }
                    (246, &[m, c, 0]) if !merged && m == merge && cont == Some(c) => {
                        self.lds_init.as_mut().expect("lds_init").phase = LdsInitPhase::LoopHdr {
                            entry_hdr,
                            hdr,
                            idx,
                            next,
                            cont,
                            cond,
                            merged: true,
                        };
                        true
                    }
                    (250, &[c, body, m])
                        if merged && m == merge && cond == Some(c) && body != merge && Some(body) != cont =>
                    {
                        let (Some(i), Some(n), Some(ct)) = (idx, next, cont) else {
                            return false;
                        };
                        self.lds_init.as_mut().expect("lds_init").phase = LdsInitPhase::LoopBody {
                            hdr,
                            idx: i,
                            next: n,
                            cont: ct,
                            body,
                            ptr: None,
                            stored: false,
                        };
                        true
                    }
                    _ => false,
                }
            }
            LdsInitPhase::LoopBody { hdr, idx, next, cont, body, ptr, stored } => match (op, args) {
                (65, &[_, id, base, i]) if base == var && i == idx => {
                    self.lds_init.as_mut().expect("lds_init").phase =
                        LdsInitPhase::LoopBody { hdr, idx, next, cont, body, ptr: Some(id), stored };
                    true
                }
                (62, &[p, val]) if ptr == Some(p) && self.value(val).and_then(|v| v.2) == Some(0) => {
                    self.lds_init.as_mut().expect("lds_init").phase =
                        LdsInitPhase::LoopBody { hdr, idx, next, cont, body, ptr, stored: true };
                    true
                }
                (249, &[t]) if t == cont && stored => {
                    self.lds_init.as_mut().expect("lds_init").phase =
                        LdsInitPhase::LoopCont { hdr, idx, next, cont, stepped: false };
                    true
                }
                _ => false,
            },
            LdsInitPhase::LoopCont { hdr, idx, next, cont, stepped } => {
                let wg_size = u64::from(self.lds_init.as_ref().expect("lds_init").wg_size);
                match (op, args) {
                    (128, &[_, id, a, b])
                        if id == next
                            && ((a == idx && self.value(b).and_then(|v| v.2) == Some(wg_size))
                                || (b == idx && self.value(a).and_then(|v| v.2) == Some(wg_size))) =>
                    {
                        self.lds_init.as_mut().expect("lds_init").phase =
                            LdsInitPhase::LoopCont { hdr, idx, next, cont, stepped: true };
                        true
                    }
                    (249, &[t]) if t == hdr && stepped => {
                        self.lds_init.as_mut().expect("lds_init").phase = LdsInitPhase::MergeWait;
                        true
                    }
                    _ => false,
                }
            }
        }
    }

    pub(super) fn lds_init_label(&mut self, id: u32) -> bool {
        let Some(l) = self.lds_init.as_mut() else {
            return true;
        };
        match l.phase {
            LdsInitPhase::Done => true,
            LdsInitPhase::Entry => self.next_block == 1 && self.blocks.get(&id) == Some(&self.order[0]),
            LdsInitPhase::SelectBody { body, .. } => id == body,
            LdsInitPhase::LoopHdr { hdr, .. } => id == hdr,
            LdsInitPhase::LoopBody { body, .. } => id == body,
            LdsInitPhase::LoopCont { cont, .. } => id == cont,
            LdsInitPhase::MergeWait if id == l.merge => {
                l.phase = LdsInitPhase::AtMerge;
                true
            }
            _ => false,
        }
    }

    /// The quad-mask prologue: the bit test, then `if (test) { OpDemoteToHelperInvocation }`, before any step.
    pub(super) fn quad_prologue(&mut self, q: Quad, op: u16, args: &[u32]) -> bool {
        let next = match (q, op, args) {
            (Quad::Test, 247, &[merge, 0]) => Quad::Select { merge },
            (Quad::Test, _, _) => return !terminator(op) && !self.effect(op, args) && !matches!(op, 224 | 225),
            (Quad::Select { merge }, 250, &[cond, body, m]) if m == merge && body != merge && self.quad_test(cond) => {
                Quad::Body { body, merge }
            }
            (Quad::Demote { merge }, 5380, []) => Quad::Leave { merge },
            (Quad::Leave { merge }, 249, &[to]) if to == merge => Quad::Join { merge },
            _ => return false,
        };
        self.quad = Some(next);
        true
    }

    /// Labels inside the prologue: its demote block, then its merge, which the entry continues in.
    pub(super) fn quad_label(&mut self, id: u32) -> bool {
        let next = match self.quad {
            None | Some(Quad::Done) => return true,
            Some(Quad::Test) => return self.next_block == 1 && self.blocks.get(&id) == Some(&self.order[0]),
            Some(Quad::Body { body, merge }) if id == body => Quad::Demote { merge },
            Some(Quad::Join { merge }) if id == merge => Quad::Done,
            _ => return false,
        };
        self.quad = Some(next);
        true
    }

    /// `cond` is the host quad-mask test `(mask >> ((u(fc.x) & 1) | (u(fc.y) & 1) << 1)) & 1 == 0` on `FragCoord`.
    pub(super) fn quad_test(&self, cond: u32) -> bool {
        let at = |id: u32, op: u16| match self.insts.get(&id) {
            Some((o, a)) if *o == op => Some(*a),
            _ => None,
        };
        let is = |id: u32, k: u64| self.value(id).and_then(|v| v.2) == Some(k);
        let low_bit = |id: u32, k: u32| -> Option<u32> {
            let &[x, one] = at(id, 199)? else { return None };
            let &[c] = at(x, 109)? else { return None };
            let &[fc, idx] = at(c, 81)? else { return None };
            (is(one, 1) && idx == k).then_some(fc)
        };
        let test = || -> Option<bool> {
            let &[keep, zero] = at(cond, 170)? else { return None };
            let &[shifted, one] = at(keep, 199)? else { return None };
            let &[mask, bit] = at(shifted, 194)? else { return None };
            let &[px, py] = at(bit, 197)? else { return None };
            let &[py, shift] = at(py, 196)? else { return None };
            let (fx, fy) = (low_bit(px, 0)?, low_bit(py, 1)?);
            let &[var] = at(fx, 61)? else { return None };
            let word = self.value(mask).and_then(|v| self.kind(v.0)) == Some(Kind::Word);
            Some(is(zero, 0) && is(one, 1) && is(shift, 1) && fx == fy && word
                && self.frag_coord.contains(&var) && self.storage(var) == Some(1))
        };
        test() == Some(true)
    }
}
