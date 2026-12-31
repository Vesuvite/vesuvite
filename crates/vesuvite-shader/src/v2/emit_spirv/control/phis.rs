use super::super::super::cfg::BlockId;
use super::super::super::ir::{DescriptorArm, IoOp, Module, Op, Ty, ValueId};
use super::super::super::schedule::{Action, Step, predicate_parts};
use super::super::types::op;
use super::super::{Ctx, DescRepr, R, refuse_at};
use vesuvite_gpu_abi::view_record::NULL_SLOT;

fn non_trivial_guard(m: &Module, g: ValueId) -> Option<ValueId> {
    if matches!(m.values.get(g.index()).map(|v| &v.op), Some(Op::Bits(b)) if *b != 0) {
        None
    } else {
        Some(g)
    }
}

impl Ctx<'_> {
    /// A branch condition or selector: one value for the whole guest wave.
    pub(super) fn wave_value(&mut self, v: ValueId) -> R<u32> {
        Ok(self.val(v))
    }

    fn phi_arms(&self, v: ValueId) -> R<Vec<(BlockId, Option<ValueId>)>> {
        let value = self.value(v);
        match &value.op {
            Op::Phi(arms) => Ok(arms.iter().map(|(e, a)| (e.from, Some(*a))).collect()),
            Op::DescriptorPhi(arms) => arms
                .iter()
                .map(|(e, a)| match a {
                    DescriptorArm::Bound(b) => Ok((e.from, Some(*b))),
                    DescriptorArm::Dead(_) => Ok((e.from, None)),
                    DescriptorArm::Pending(_) => Err(refuse_at(value.offset, "pending descriptor arm")),
                })
                .collect(),
            _ => unreachable!(),
        }
    }

    pub(in crate::v2::emit_spirv) fn phi_null_val(&mut self, v: ValueId, ty: u32) -> R<u32> {
        match self.value(v).ty {
            Ty::Desc(_) => match self.desc_repr(v) {
                Some(DescRepr::Slot) => Ok(self.uc(NULL_SLOT)),
                Some(DescRepr::Bda) => Ok(self.s.null(ty)),
                None => Err(refuse_at(self.offset(v), "descriptor phi missing desc_repr")),
            },
            _ => Ok(self.s.null(ty)),
        }
    }

    pub(super) fn phi(&mut self, step: Step, emitted: &[bool]) -> R<()> {
        let v = step.value;
        let value = self.value(v);
        if value.ty == Ty::Effect || !self.live[v.index()] {
            return Ok(());
        }
        // Samplers read it as one static sampler; any other reader finds it undefined and refuses.
        if matches!(value.op, Op::DescriptorPhi(_)) && self.m.immediate_sampler_words(v).is_some() {
            return Ok(());
        }
        if self.vals.is_defined(v) {
            return Ok(());
        }
        let ty = self.value_ty(v)?;
        let arms = self.phi_arms(v)?;
        let mut resolved: Vec<(BlockId, Option<(u32, bool)>)> = Vec::with_capacity(arms.len());
        let mut same: Option<u32> = None;
        let mut elidable = true;
        for (from, arg) in arms {
            if !emitted.get(from.0).copied().unwrap_or(false) {
                continue;
            }
            if arg == Some(v) {
                resolved.push((from, None));
                continue;
            }
            let dom_ok = match arg {
                Some(a) => self.vals.is_defined(a),
                None => true,
            };
            let a_id = match arg {
                Some(a) => self.val(a),
                None => self.phi_null_val(v, ty)?,
            };
            if !dom_ok {
                elidable = false;
            } else if let Some(prev) = same {
                if prev != a_id {
                    elidable = false;
                }
            } else {
                same = Some(a_id);
            }
            resolved.push((from, Some((a_id, self.vals.forward_reads(a_id) > 0))));
        }
        if elidable && let Some(same_id) = same {
            let key = self.vals.lookup(v).unwrap_or(same_id);
            if self.vals.alias(v, same_id) {
                self.vals.define(v, same_id);
            } else if !self.elide_phi_placeholder(v, key, same_id) {
                return self.emit_value_phi(v, ty, resolved);
            }
            return Ok(());
        }
        self.emit_value_phi(v, ty, resolved)
    }

    /// The `OpPhi` of a value phi under its reserved id, self arms naming the result.
    fn emit_value_phi(&mut self, v: ValueId, ty: u32, resolved: Vec<(BlockId, Option<(u32, bool)>)>) -> R<()> {
        let id = self.vals.get(&mut self.s, v);
        self.note_ty(id, ty);
        let args: Vec<(BlockId, u32, bool)> = resolved
            .into_iter()
            .map(|(from, a)| match a {
                Some((x, fwd)) => (from, x, fwd),
                None => (from, id, false),
            })
            .collect();
        self.emit_phi(ty, id, &args);
        self.note_slice(id, self.f.slice);
        self.vals.define(v, id);
        Ok(())
    }

    /// `OpPhi` over `(predecessor, value, forward)` arms; predecessor labels and forward placeholder values are patched later.
    pub(super) fn emit_phi(&mut self, ty: u32, id: u32, arms: &[(BlockId, u32, bool)]) {
        let base = self.f.words.len() + 1;
        let mut args = vec![ty, id];
        for &(from, a, fwd) in arms {
            args.extend([a, 0]);
            if fwd {
                self.f.record_phi_val_patch(base + args.len() - 2, a);
            }
            self.phi_patches.push((base + args.len() - 1, from));
        }
        self.f.raw(op::PHI, &args);
    }

    fn is_gs_alloc(&self, v: ValueId) -> bool {
        matches!(&self.value(v).op, Op::Io(io) if matches!(io.op, IoOp::GsAllocReq { .. }))
    }

    fn conjoin_predicates(&mut self, terms: &[u32]) -> Option<u32> {
        let mut acc = None;
        for &p in terms {
            acc = Some(match acc {
                None => p,
                Some(a) => {
                    let b = self.s.bool();
                    self.f.op(&mut self.s, op::LOGICAL_AND, b, &[a, p])
                }
            });
        }
        acc
    }

    /// The predicate of an effect: lowered guard when `predicates_lowered`, else `LaneBit(mask)` + guard.
    pub(in crate::v2::emit_spirv) fn predicate(&mut self, step: &Step) -> R<Option<u32>> {
        if matches!(step.action, Action::Barrier | Action::Compute | Action::Exchange { .. })
            || !matches!(self.value(step.value).op, Op::Mem(_) | Op::Io(_))
        {
            return Ok(None);
        }
        let host = self.plan.host();
        if host.lowering_meta.predicates_lowered {
            let v = self.value(step.value);
            let wave_level = v.op.traits().wave_level;
            return match &v.op {
                Op::Mem(a) => {
                    if self.mem_plan_for(step.value)?.already_guarded {
                        return Ok(None);
                    }
                    let guard = a.guard.and_then(|g| non_trivial_guard(self.m, g));
                    Ok(guard.map(|g| self.val(g)))
                }
                Op::Io(io) => {
                    if !wave_level || self.is_gs_alloc(step.value) {
                        let g = io.guard.and_then(|g| non_trivial_guard(self.m, g));
                        return Ok(g.map(|g| self.val(g)));
                    }
                    Ok(None)
                }
                _ => Ok(None),
            };
        }
        let (masks, guard) = predicate_parts(self.m, step.value);
        let mut terms = Vec::new();
        for m in masks {
            let word = self.val(m);
            terms.push(self.lane_bit_half(word, 0)?);
        }
        if let Some(g) = guard {
            terms.push(self.val(g));
        }
        Ok(self.conjoin_predicates(&terms))
    }
}
