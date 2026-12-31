use super::super::cfg::{BlockId, EdgeId};
use super::super::contracts::{Phase, Refusal, V2Error};
use super::super::ir::{EffectId, ExecMask, Invalid, Op, Ty, ValueId};
use super::admit::{Operand, Owner};
use super::skeleton::{EffectSlot, ModeState, Site, Skeleton};
use crate::gfx10;

/// One owner's view of one site. Fills are checked per definition.
pub struct SiteCx<'a> {
    skeleton: &'a mut Skeleton,
    site: usize,
    who: Owner,
}

impl<'a> SiteCx<'a> {
    pub(super) fn new(skeleton: &'a mut Skeleton, site: usize, who: Owner) -> Self {
        Self {
            skeleton,
            site,
            who,
        }
    }
    fn site(&self) -> &Site {
        &self.skeleton.sites[self.site]
    }
    pub fn inst(&self) -> &gfx10::Instruction {
        &self.skeleton.code[self.site().inst as usize].0
    }
    pub fn fields(&self) -> &gfx10::Fields {
        &self.skeleton.code[self.site().inst as usize].1
    }
    pub fn exec(&self) -> ExecMask {
        self.site().exec
    }
    /// MODE with the `ModeState::bits` no reaching path agrees on; a reader of those bits must refuse.
    pub fn mode_lat(&self) -> (ModeState, u32) {
        (self.site().mode, self.site().mode_unknown)
    }
    pub fn mode(&self) -> ModeState {
        self.site().mode
    }
    pub fn refuse(&self, phase: Phase, obligation: &'static str) -> V2Error {
        V2Error::Refused(Refusal {
            phase,
            offset: Some(self.site().offset),
            obligation,
            pass: None,
        })
    }

    /// The reaching value of `operand` as `as_ty`; a different type is a demand resolved at seal.
    pub fn read(&mut self, operand: Operand, as_ty: Ty) -> Result<ValueId, V2Error> {
        let value = self
            .site()
            .uses
            .iter()
            .find(|u| u.operand == operand)
            .map(|u| u.value)
            .ok_or_else(|| self.refuse(Phase::Lift, "read of an operand the site does not use"))?;
        Ok(self.skeleton.demand(value, as_ty))
    }

    pub fn konst(&mut self, ty: Ty, bits: u64) -> ValueId {
        self.push(ty, Op::Bits(bits))
    }

    pub fn ty(&self, v: ValueId) -> Ty {
        self.skeleton.module.values[v.index()].ty
    }

    pub fn push(&mut self, ty: Ty, op: Op) -> ValueId {
        let offset = self.site().offset;
        let id = self.skeleton.value(offset, ty, op);
        self.skeleton.sites[self.site].prelude.push(id);
        id
    }

    /// A value at `block`'s head, after its leading phis (descriptor and index phis at merges).
    pub fn push_at_head(&mut self, block: BlockId, ty: Ty, op: Op) -> ValueId {
        let offset = self.site().offset;
        let id = self.skeleton.value(offset, ty, op);
        self.skeleton.heads.push((block, id));
        id
    }

    /// A value placed right after `anchor` at seal; its operands must dominate `anchor`.
    pub fn push_after(&mut self, anchor: ValueId, ty: Ty, op: Op) -> ValueId {
        let offset = self.site().offset;
        let id = self.skeleton.value(offset, ty, op);
        self.skeleton.derived.push((anchor, id));
        id
    }

    /// The incoming edges of `block`, ordered by source block then successor ordinal.
    pub fn block_incoming_edges(&self, block: BlockId) -> Vec<EdgeId> {
        let mut out = Vec::new();
        for (i, b) in self.skeleton.module.blocks.iter().enumerate() {
            for (successor, e) in b.terminator.edges().enumerate() {
                if e.to == block {
                    out.push(EdgeId {
                        from: BlockId(i),
                        successor,
                    });
                }
            }
        }
        out
    }

    /// A definition's stable value, even when another owner fills it.
    pub fn def_value(&self, operand: Operand) -> Option<ValueId> {
        self.site()
            .defs
            .iter()
            .find(|d| d.operand == operand)
            .map(|d| d.value)
    }

    pub fn fill(&mut self, operand: Operand, ty: Ty, op: Op) -> Result<ValueId, V2Error> {
        let def = *self
            .site()
            .defs
            .iter()
            .find(|d| d.operand == operand)
            .ok_or_else(|| {
                self.refuse(Phase::Lift, "fill of an operand the site does not define")
            })?;
        if def.owner != self.who
            || !matches!(
                self.skeleton.module.values[def.value.index()].op,
                Op::Slot(_)
            )
            || matches!(op, Op::Slot(_))
            || ty == Ty::Effect
        {
            return Err(Invalid::Owner(def.slot).into());
        }
        let v = &mut self.skeleton.module.values[def.value.index()];
        v.ty = ty;
        v.op = op;
        Ok(def.value)
    }

    pub(super) fn next_effect(&self) -> Result<EffectSlot, V2Error> {
        let values = &self.skeleton.module.values;
        self.site()
            .effects
            .iter()
            .find(|e| e.owner == self.who && matches!(values[e.value.index()].op, Op::Slot(_)))
            .copied()
            .ok_or_else(|| self.refuse(Phase::Lift, "no unfilled effect slot for this owner"))
    }

    /// Fill this owner's next unfilled effect slot; the op must be ordered after the slot's token.
    pub fn fill_effect(&mut self, op: Op) -> Result<EffectId, V2Error> {
        let slot = self.next_effect()?;
        if op.traits().effect != Some(slot.after) {
            return Err(Invalid::Owner(slot.slot).into());
        }
        let v = &mut self.skeleton.module.values[slot.value.index()];
        v.op = op;
        Ok(EffectId(slot.value))
    }

    /// Elide this owner's next unfilled effect slot: seal rewrites its uses to the token it returns and drops it.
    pub fn elide_effect(&mut self) -> Result<EffectId, V2Error> {
        let slot = self.next_effect()?;
        self.skeleton.module.values[slot.value.index()].op = Op::Bitcast(slot.after.0);
        self.skeleton.elided.push((slot.value, slot.after));
        Ok(slot.after)
    }
}
