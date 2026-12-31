use super::trace::EmissionTrace;
use super::trace_tables::{
    ANY, ATOMIC_LOAD, BALLOT, BALLOT_FIND_LSB, BALLOT_FIND_MSB, BROADCAST, BROADCAST_FIRST,
    CAS_BODY, CasLoop, ELECT, EXT_INST, LOGICAL_AND, LOGICAL_NOT, LOGICAL_OR, PHI, SELECT,
    word_groups,
};
use crate::v2::ir::{Address, AtomicOp, MemOp, Op, ValueId};

impl<'a> EmissionTrace<'a> {
    /// The host lowered serial stores or atomics, whose block facts `check_lowered_serials` reads.
    pub(super) fn lowers_serials(&self) -> bool {
        !self.lowered_serial_stores.is_empty() || !self.lowered_serial_atomics.is_empty()
    }

    pub(super) fn check_lowered_serials(&self) -> bool {
        let lookup = |v: ValueId| -> Option<u32> { self.val_ids.get(&v).copied() };
        let root = |id: u32| self.value(id).map_or(id, |v| v.1);
        let store_writes = |sid: ValueId| -> Option<u32> {
            let Op::Mem(a) = &self.module.values[sid.index()].op else {
                return None;
            };
            let &[d] = a.data.as_slice() else {
                return None;
            };
            let ty = self.module.values[d.index()].ty;
            if a.flags.byte || ty.bits() == Some(16) {
                return Some(2);
            }
            Some(word_groups(a, ty)?.into_iter().sum())
        };
        let check_msb_source = |src_id: u32, lo_id: u32, hi_id: u32| -> bool {
            let Some([sg1, ballot]) = self.collective_args(root(src_id), BALLOT_FIND_MSB) else {
                return false;
            };
            let Some([sg2, from]) = self.collective_args(root(ballot), BALLOT) else {
                return false;
            };
            let Some([upper, yes, no]) = self.collective_args(root(from), SELECT) else {
                return false;
            };
            let Some([sg3, hi_arg]) = self.collective_args(root(upper), ANY) else {
                return false;
            };
            self.subgroup(sg1)
                && self.subgroup(sg2)
                && self.subgroup(sg3)
                && root(hi_arg) == root(hi_id)
                && root(yes) == root(hi_id)
                && root(no) == root(lo_id)
        };
        for s in self.lowered_serial_stores {
            let (Some(_), Some(&elected_lbl), Some(&joined_lbl), Some(&merge_lbl)) = (
                self.labels.get(&s.pre),
                self.labels.get(&s.elected),
                self.labels.get(&s.joined),
                self.labels.get(&s.merge),
            ) else {
                return false;
            };
            let mut expected_writes = 0u32;
            for &hs in &s.host_stores {
                let Some(w) = store_writes(hs) else {
                    return false;
                };
                expected_writes += w;
            }
            if self.elected_writes.get(&s.elected).copied().unwrap_or(0) != expected_writes {
                return false;
            }
            let Some(src_lane) = lookup(s.source_lane) else {
                return false;
            };
            if s.uniform {
                let (Some(a0), Some(a1)) = (lookup(s.remaining[0]), lookup(s.remaining[1])) else {
                    return false;
                };
                if !check_msb_source(src_lane, a0, a1) {
                    return false;
                }
                let Some(&[cond, yes, no]) = self.ir_branches.get(&s.pre) else {
                    return false;
                };
                if yes != elected_lbl || no != merge_lbl {
                    return false;
                }
                let Some([any, elect]) = self.collective_args(root(cond), LOGICAL_AND) else {
                    return false;
                };
                let any_ok = self.collective_args(root(any), ANY).is_some_and(|[sg, left]| {
                    self.subgroup(sg) && self.collective_args::<2>(root(left), LOGICAL_OR).is_some()
                });
                let elect_ok = self.collective_args(root(elect), ELECT).is_some_and(|[sg]| self.subgroup(sg));
                if !any_ok || !elect_ok {
                    return false;
                }
            } else {
                let (Some(hdr), Some(body), Some(cont), Some(hits)) = (s.header, s.body, s.continuing, s.hits) else {
                    return false;
                };
                let (Some(&hdr_lbl), Some(&body_lbl), Some(&cont_lbl)) =
                    (self.labels.get(&hdr), self.labels.get(&body), self.labels.get(&cont))
                else {
                    return false;
                };
                let (Some(r0), Some(r1), Some(h0), Some(h1)) = (
                    lookup(s.remaining[0]),
                    lookup(s.remaining[1]),
                    lookup(hits[0]),
                    lookup(hits[1]),
                ) else {
                    return false;
                };
                if !check_msb_source(src_lane, h0, h1) {
                    return false;
                }
                if self.loop_merges.get(&hdr_lbl) != Some(&(merge_lbl, cont_lbl)) {
                    return false;
                }
                let Some(&[h_cond, h_yes, h_no]) = self.ir_branches.get(&hdr) else {
                    return false;
                };
                let hdr_ok = h_yes == body_lbl
                    && h_no == merge_lbl
                    && self.collective_args(root(h_cond), ANY).is_some_and(|[sg, left]| {
                        self.subgroup(sg) && self.collective_args(root(left), LOGICAL_OR) == Some([r0, r1])
                    });
                let Some(&[b_cond, b_yes, b_no]) = self.ir_branches.get(&body) else {
                    return false;
                };
                let body_ok = b_yes == elected_lbl
                    && b_no == joined_lbl
                    && self.collective_args(root(b_cond), ELECT).is_some_and(|[sg]| self.subgroup(sg));
                let retire_ok = [(r0, h0), (r1, h1)].into_iter().all(|(rk, hk)| {
                    matches!(self.collective_args(rk, PHI), Some([_, from, kept, c]) if c == cont_lbl && from != cont_lbl
                        && self.collective_args(root(kept), LOGICAL_AND).is_some_and(|[r, n]| r == rk && self.collective_args(root(n), LOGICAL_NOT) == Some([hk])))
                });
                if !hdr_ok || !body_ok || !retire_ok {
                    return false;
                }
            }
        }
        for sa in self.lowered_serial_atomics {
            let (Some(&hdr_lbl), Some(&body_lbl), Some(&elected_lbl), Some(&joined_lbl), Some(&cont_lbl), Some(&merge_lbl)) = (
                self.labels.get(&sa.header),
                self.labels.get(&sa.body),
                self.labels.get(&sa.elected),
                self.labels.get(&sa.joined),
                self.labels.get(&sa.continuing),
                self.labels.get(&sa.merge),
            ) else {
                return false;
            };
            let (Some(r0), Some(r1), Some(bcast), Some(low), Some(first)) = (
                lookup(sa.remaining[0]),
                lookup(sa.remaining[1]),
                lookup(sa.broadcast_old),
                lookup(sa.low_pred),
                lookup(sa.served_lane),
            ) else {
                return false;
            };
            let low_ok = self.collective_args(root(low), ANY).is_some_and(|[sg, x]| self.subgroup(sg) && root(x) == root(r0));
            let first_ok = self.collective_args(root(first), BALLOT_FIND_LSB).is_some_and(|[sg1, bal]| {
                self.subgroup(sg1)
                    && self.collective_args(root(bal), BALLOT).is_some_and(|[sg2, pick]| {
                        self.subgroup(sg2)
                            && self.collective_args(root(pick), SELECT) == Some([low, r0, r1])
                    })
            });
            if !low_ok || !first_ok {
                return false;
            }
            if self.loop_merges.get(&hdr_lbl) != Some(&(merge_lbl, cont_lbl)) {
                return false;
            }
            let Some(&[h_cond, h_yes, h_no]) = self.ir_branches.get(&sa.header) else {
                return false;
            };
            let hdr_ok = h_yes == body_lbl
                && h_no == merge_lbl
                && self.collective_args(root(h_cond), ANY).is_some_and(|[sg, left]| {
                    self.subgroup(sg) && self.collective_args(root(left), LOGICAL_OR) == Some([r0, r1])
                });
            let Some(&[b_cond, b_yes, b_no]) = self.ir_branches.get(&sa.body) else {
                return false;
            };
            let body_ok = b_yes == elected_lbl
                && b_no == joined_lbl
                && self.collective_args(root(b_cond), ELECT).is_some_and(|[sg]| self.subgroup(sg));
            let bcast_ok = self.collective_args(root(bcast), BROADCAST_FIRST).is_some_and(|[sg, _]| self.subgroup(sg));
            let writes_ok = self.elected_writes.get(&sa.elected).copied().unwrap_or(0) == 1;
            let retire_ok = [r0, r1].into_iter().all(|rk| {
                matches!(self.collective_args(rk, PHI), Some([_, from, kept, c]) if c == cont_lbl && from != cont_lbl
                    && self.collective_args(root(kept), LOGICAL_AND).is_some_and(|[r, n]| r == rk && self.collective_args::<1>(root(n), LOGICAL_NOT).is_some()))
            });
            let ptr_ok = match &self.module.values[sa.host_atomic.index()].op {
                Op::Mem(a) => match a.address {
                    Address::Lds { offsets, .. } => self
                        .elected_atomic_ptr
                        .get(&sa.elected)
                        .and_then(|&ptr| self.serial_pick([r0, r1], ptr, u64::from(offsets[0])))
                        .is_some_and(|(pf, pl, _)| pf == first && pl == low),
                    _ => false,
                },
                _ => false,
            };
            let cas_ok = match &self.module.values[sa.host_atomic.index()].op {
                Op::Mem(a) => match a.op {
                    MemOp::Atomic {
                        op: aop @ (AtomicOp::Inc | AtomicOp::Dec | AtomicOp::FAdd | AtomicOp::FMin | AtomicOp::FMax | AtomicOp::FCmpSwap),
                        ..
                    } => self.elected_cas.get(&sa.elected).is_some_and(|&(ptr, got, new, old, cas_body)| {
                        self.cas_operands_at(aop, ptr, got, new, old, first, low, cas_body)
                            .is_some_and(|(_, cas)| self.cas_exits(cas))
                    }),
                    _ => true,
                },
                _ => false,
            };
            if !hdr_ok || !body_ok || !bcast_ok || !writes_ok || !retire_ok || !ptr_ok || !cas_ok {
                return false;
            }
        }
        true
    }

    /// `id` is `Broadcast(Select(low, x0, x1), first)`, a serial round's served operand: `[x0, x1]`.
    pub(super) fn served(&self, id: u32, first: u32, low: u32) -> Option<[u32; 2]> {
        let [s, picked, f] = self.collective_args(id, BROADCAST)?;
        let [l, x0, x1] = self.collective_args(picked, SELECT)?;
        (self.subgroup(s) && f == first && l == low).then_some([x0, x1])
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn cas_operands_at(&self, aop: AtomicOp, pointer: u32, got: u32, new: u32, old: u32, first: u32, low: u32, body: u32) -> Option<(Vec<u32>, CasLoop)> {
        let header = *self.phi_blocks.get(&old)?;
        let &(merge, cont) = self.loop_merges.get(&header)?;
        let [init, from, seen, back] = self.collective_args(old, PHI)?;
        let [p, _, _] = self.collective_args(init, ATOMIC_LOAD)?;
        if back != cont || from == cont || p != pointer {
            return None;
        }
        let mut found: Vec<u32> = Vec::new();
        let mut work = vec![(new, 0u8)];
        while let Some((x, hops)) = work.pop() {
            if x == old || self.value(x).is_some_and(|v| v.2.is_some()) {
                continue;
            }
            if self.served(x, first, low).is_some() {
                if !found.contains(&x) {
                    found.push(x);
                }
                continue;
            }
            let (o, args) = self.collective.get(&x)?;
            if hops == 4 || !CAS_BODY.contains(o) {
                return None;
            }
            let args = if *o == EXT_INST { args.get(2..)? } else { *args };
            work.extend(args.iter().map(|&y| (y, hops + 1)));
        }
        let ids = match aop {
            AtomicOp::FCmpSwap => {
                let [_, src, keep] = self.collective_args(new, SELECT)?;
                let cmp = found.iter().copied().find(|&x| x != src)?;
                (keep == old && found.len() == 2 && found.contains(&src)).then(|| vec![src, cmp])?
            }
            _ => (found.len() == 1).then_some(found)?,
        };
        Some((ids, CasLoop { old, got, seen, body, merge, cont }))
    }

    /// The lane a serial round serves and its address: `first = FindLSB(Ballot(Select(low, remaining low, remaining
    /// high)))` with `low = Any(remaining low)`, and `pointer` the dword of `Broadcast(Select(low, at low, at high), first)`.
    pub(super) fn serial_pick(&self, remaining: [u32; 2], pointer: u32, offset: u64) -> Option<(u32, u32, [u32; 2])> {
        let Some((65, chain)) = self.addressing.get(&pointer) else {
            return None;
        };
        let &[_, dword] = *chain else {
            return None;
        };
        let [s0, candidate, first] = self.collective_args(self.lds_dword(dword, offset)?, BROADCAST)?;
        let [low, at0, at1] = self.collective_args(candidate, SELECT)?;
        let [s1, ballot] = self.collective_args(first, BALLOT_FIND_LSB)?;
        let [s2, pick] = self.collective_args(ballot, BALLOT)?;
        let [picked, r0, r1] = self.collective_args(pick, SELECT)?;
        let [s3, voted_low] = self.collective_args(low, ANY)?;
        let ok = [s0, s1, s2, s3].iter().all(|&s| self.subgroup(s))
            && picked == low
            && [r0, r1] == remaining
            && voted_low == remaining[0];
        ok.then_some((first, low, [at0, at1]))
    }
}
