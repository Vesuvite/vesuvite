use crate::v2::cfg::{BlockId, EdgeId};
use crate::v2::contracts::{Phase, V2Error, refuse};
use crate::v2::ir::{BoolOp, FxMap, HostOp, Module, Op, Ty, Value, ValueId};

pub(super) fn ensure_effect_chain(m: &mut Module) -> Result<(), V2Error> {
    if m.values.iter().any(|v| v.ty == Ty::Effect) {
        let entry = &mut m.blocks[m.entry.0].instructions;
        if let Some(pos) = entry.iter().position(|&id| matches!(m.values[id.index()].op, Op::EntryEffect))
            && pos > 0
        {
            let id = entry.remove(pos);
            entry.insert(0, id);
        }
        return Ok(());
    }
    let entry_id = ValueId(m.values.len() as u32);
    m.values.push(Value { offset: 0, ty: Ty::Effect, op: Op::EntryEffect, guard: None });
    m.blocks[m.entry.0].instructions.insert(0, entry_id);
    if m.blocks.len() == 1 {
        return Ok(());
    }
    let mut incoming: Vec<Vec<EdgeId>> = vec![Vec::new(); m.blocks.len()];
    for (bi, b) in m.blocks.iter().enumerate() {
        for (successor, e) in b.terminator.edges().enumerate() {
            incoming[e.to.0].push(EdgeId { from: BlockId(bi), successor });
        }
    }
    let mut tails = vec![entry_id; m.blocks.len()];
    for bi in 0..m.blocks.len() {
        if bi == m.entry.0 {
            continue;
        }
        if incoming[bi].is_empty() {
            return Err(refuse(Phase::Wave, "effectless unreachable block in split exchange"));
        }
        let phi_id = ValueId(m.values.len() as u32);
        m.values.push(Value { offset: 0, ty: Ty::Effect, op: Op::Phi(Vec::new()), guard: None });
        m.blocks[bi].instructions.insert(0, phi_id);
        tails[bi] = phi_id;
    }
    for bi in 0..m.blocks.len() {
        if bi == m.entry.0 {
            continue;
        }
        let arms: Vec<(EdgeId, ValueId)> = incoming[bi].iter().map(|&e| (e, tails[e.from.0])).collect();
        m.values[tails[bi].index()].op = Op::Phi(arms);
    }
    Ok(())
}

#[derive(Default)]
pub(super) struct LoweringConsts {
    map: FxMap<(Ty, u64), ValueId>,
}

impl LoweringConsts {
    pub(super) fn bits_alloc(&mut self, m: &mut Module, ty: Ty, bits: u64) -> (ValueId, bool) {
        if let Some(&id) = self.map.get(&(ty, bits)) {
            return (id, false);
        }
        let id = ValueId(m.values.len() as u32);
        m.values.push(Value { offset: 0, ty, op: Op::Bits(bits), guard: None });
        self.map.insert((ty, bits), id);
        (id, true)
    }

    pub(super) fn bits(&mut self, m: &mut Module, ty: Ty, bits: u64) -> ValueId {
        let (id, is_new) = self.bits_alloc(m, ty, bits);
        if is_new {
            let entry = &mut m.blocks[m.entry.0].instructions;
            let at = entry
                .iter()
                .take_while(|&&x| matches!(m.values[x.index()].op, Op::EntryExec | Op::EntryEffect | Op::Bits(_)))
                .count();
            entry.insert(at, id);
        }
        id
    }
}

pub(super) fn leading_phi_count(m: &Module, block: BlockId) -> usize {
    m.blocks[block.0]
        .instructions
        .iter()
        .take_while(|&&x| matches!(m.values[x.index()].op, Op::Phi(_) | Op::DescriptorPhi(_)))
        .count()
}

pub(super) fn append_val(m: &mut Module, block: BlockId, offset: usize, ty: Ty, op: Op) -> ValueId {
    let id = ValueId(m.values.len() as u32);
    m.values.push(Value { offset, ty, op, guard: None });
    m.blocks[block.0].instructions.push(id);
    id
}

fn insert_val_at(m: &mut Module, block: BlockId, pos: usize, offset: usize, ty: Ty, op: Op) -> ValueId {
    let id = ValueId(m.values.len() as u32);
    m.values.push(Value { offset, ty, op, guard: None });
    m.blocks[block.0].instructions.insert(pos, id);
    id
}

fn insert_val_after_phis(m: &mut Module, block: BlockId, offset: usize, ty: Ty, op: Op) -> ValueId {
    let pos = leading_phi_count(m, block);
    insert_val_at(m, block, pos, offset, ty, op)
}

pub(super) fn bool_not(c: ValueId) -> Op {
    Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: c, rhs: None })
}

pub(super) fn bool_and(a: ValueId, b: ValueId) -> Op {
    Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: a, rhs: Some(b) })
}

pub(super) fn bool_not_end(m: &mut Module, block: BlockId, offset: usize, c: ValueId) -> ValueId {
    append_val(m, block, offset, Ty::BOOL, bool_not(c))
}

pub(super) fn bool_and_end(m: &mut Module, block: BlockId, offset: usize, a: ValueId, b: ValueId) -> ValueId {
    append_val(m, block, offset, Ty::BOOL, bool_and(a, b))
}

pub(super) fn bool_and_after_phis(m: &mut Module, block: BlockId, offset: usize, a: ValueId, b: ValueId) -> ValueId {
    insert_val_after_phis(m, block, offset, Ty::BOOL, bool_and(a, b))
}

pub(super) fn block_offset(m: &Module, block: BlockId) -> usize {
    m.blocks[block.0]
        .instructions
        .iter()
        .rev()
        .map(|id| m.values[id.index()].offset)
        .find(|&o| o != 0)
        .unwrap_or(0)
}
