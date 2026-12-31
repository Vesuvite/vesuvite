//! E: private-memory promotion.
use super::super::cfg::EdgeId;
use super::super::contracts::{Phase, V2Error, refuse};
use super::super::ir::{
    Address, Args, EffectId, ExecMask, FxMap, MemAccess, MemFlags, MemOp, MemSpace, Module, Op, Scalar,
    Ty, ValueId,
};
use super::{Forward, Tree, ones, push};
use std::collections::BTreeSet;

fn konst(m: &Module, v: ValueId) -> Option<u64> {
    match m.values.get(v.index())?.op {
        Op::Bits(k) => Some(k),
        _ => None,
    }
}

/// Constant byte address of a private access, in the C/E/G `Address::Offset` convention.
fn byte_address(m: &Module, a: &MemAccess) -> Option<u32> {
    let opt = |v: Option<ValueId>| v.map_or(Some(0), |v| konst(m, v));
    let total = match &a.address {
        Address::Offset {
            index,
            offset,
            soffset,
            constant,
        } => {
            if opt(*index)? != 0 {
                return None;
            }
            i64::from(*constant) + opt(*offset)? as i64 + opt(*soffset)? as i64
        }
        Address::Pointer {
            address,
            offset,
            constant,
        } => konst(m, *address)? as i64 + opt(*offset)? as i64 + i64::from(*constant),
        _ => return None,
    };
    u32::try_from(total).ok().filter(|b| b % 4 == 0)
}

/// Dword count of a value type that promotion can split and rebuild exactly.
fn dwords(ty: Ty) -> Option<u32> {
    match ty {
        Ty::S(Scalar::U32 | Scalar::F32 | Scalar::U64 | Scalar::F64) => Some(ty.bits()? / 32),
        Ty::V(Scalar::U16 | Scalar::F16, 2 | 4) => Some(ty.bits()? / 32),
        Ty::V(s @ (Scalar::U32 | Scalar::F32 | Scalar::U64 | Scalar::F64), n) if n >= 2 => {
            Some(s.bits() / 32 * u32::from(n))
        }
        _ => None,
    }
}

fn access_dwords(m: &Module, a: &MemAccess) -> Option<u32> {
    match a.op {
        MemOp::Load => dwords(a.result?),
        MemOp::Store => {
            let mut n = 0;
            for &d in a.data.as_slice() {
                n += dwords(m.values[d.index()].ty)?;
            }
            Some(n)
        }
        _ => None,
    }
}

fn is_zero_init(m: &Module, a: &MemAccess) -> Option<u32> {
    let full = ones(m.guest);
    let shape = a.op == MemOp::Store
        && a.space == MemSpace::Private
        && a.guard.is_none()
        && konst(m, a.lanes.0) == Some(full)
        && matches!(a.data.as_slice(), [d] if konst(m, *d) == Some(0) && m.values[d.index()].ty == Ty::U32);
    if shape { byte_address(m, a) } else { None }
}

/// F231: make the initial zero of every private word a load may read explicit, before any promotion.
pub(super) fn model_initial_zero(m: &mut Module) -> Result<(), V2Error> {
    let mut words = BTreeSet::new();
    let mut unknown = false;
    for v in &m.values {
        let Op::Mem(a) = &v.op else {
            continue;
        };
        let reads = !matches!(a.op, MemOp::Store);
        match a.space {
            MemSpace::Private if reads => match (byte_address(m, a), access_dwords(m, a)) {
                (Some(byte), Some(n)) => words.extend(byte / 4..byte / 4 + n),
                _ => unknown = true,
            },
            MemSpace::Flat if reads => unknown = true,
            _ => {}
        }
    }
    if unknown {
        words.extend(0..m.private_words);
    }
    if words.is_empty() {
        return Ok(());
    }
    let entry = m.entry.0;
    let start = m.blocks[entry]
        .instructions
        .iter()
        .copied()
        .find(|v| matches!(m.values[v.index()].op, Op::EntryEffect))
        .ok_or_else(|| refuse(Phase::Optimize, "private memory without an entry effect"))?;
    let mut tail = start;
    'chain: loop {
        for &id in &m.blocks[entry].instructions {
            if let Op::Mem(a) = &m.values[id.index()].op
                && a.after.0 == tail
                && let Some(byte) = is_zero_init(m, a)
            {
                words.remove(&(byte / 4));
                tail = id;
                continue 'chain;
            }
        }
        break;
    }
    if words.is_empty() {
        return Ok(());
    }
    let first_new = m.values.len();
    let zero = push(m, 0, Ty::U32, Op::Bits(0));
    let lanes = push(m, 0, Ty::Mask, Op::Bits(ones(m.guest)));
    let mut inserted = vec![zero, lanes];
    let mut after = tail;
    for word in words {
        let byte = i32::try_from(word * 4)
            .map_err(|_| refuse(Phase::Optimize, "private word out of range"))?;
        let store = MemAccess {
            after: EffectId(after),
            op: MemOp::Store,
            space: MemSpace::Private,
            descriptor: None,
            sampler: None,
            address: Address::Offset {
                index: None,
                offset: None,
                soffset: None,
                constant: byte,
            },
            data: Args::new(&[zero]),
            result: None,
            format: None,
            dmask: 0,
            flags: MemFlags::default(),
            lanes: ExecMask(lanes),
            guard: None,
            view: None,
        };
        after = push(m, 0, Ty::Effect, Op::Mem(Box::new(store)));
        inserted.push(after);
    }
    let last = after;
    m.for_each_use_mut(|site, v| {
        let new = match site {
            super::super::ir::UseSite::Operand(owner, _) => owner.index() >= first_new,
            _ => false,
        };
        if *v == tail && !new {
            *v = last;
        }
    });
    let list = &mut m.blocks[entry].instructions;
    let at = list.iter().position(|&v| v == tail).map_or(0, |p| p + 1);
    list.splice(at..at, inserted);
    Ok(())
}

struct Slot {
    byte: u32,
    dwords: u32,
}

/// Promote non-escaping private words to SSA with dominance-frontier phis; refuses nothing, skips unprovable modules.
pub(super) fn promote(m: &mut Module, tree: &Tree) -> Result<bool, V2Error> {
    let mut slots: FxMap<ValueId, Slot> = FxMap::default();
    let mut order: Vec<ValueId> = Vec::new();
    for (i, v) in m.values.iter().enumerate() {
        let Op::Mem(a) = &v.op else {
            continue;
        };
        match a.space {
            MemSpace::Flat => return Ok(false),
            MemSpace::Private => {}
            _ => continue,
        }
        let plain = a.guard.is_none()
            && a.format.is_none()
            && a.descriptor.is_none()
            && a.sampler.is_none()
            && !a.flags.d16
            && !a.flags.tfe
            && !a.flags.lwe
            && matches!(a.op, MemOp::Load | MemOp::Store);
        let (Some(byte), Some(dwords), true) = (byte_address(m, a), access_dwords(m, a), plain)
        else {
            return Ok(false);
        };
        slots.insert(ValueId(i as u32), Slot { byte, dwords });
        order.push(ValueId(i as u32));
    }
    if slots.is_empty() {
        return Ok(false);
    }
    let n_blocks = m.blocks.len();
    let entry = m.entry.0;
    let mut preds: Vec<Vec<EdgeId>> = vec![Vec::new(); n_blocks];
    for (b, block) in m.blocks.iter().enumerate() {
        for (k, e) in block.terminator.edges().enumerate() {
            preds[e.to.0].push(EdgeId {
                from: super::super::cfg::BlockId(b),
                successor: k,
            });
        }
    }
    if !preds[entry].is_empty() {
        return Ok(false);
    }
    let mut word_of: FxMap<u32, usize> = FxMap::default();
    // Words number in value order: each word's phis are created and placed in this order.
    for s in order.iter().map(|id| &slots[id]) {
        for w in s.byte / 4..s.byte / 4 + s.dwords {
            let next = word_of.len();
            word_of.entry(w).or_insert(next);
        }
    }
    let words = word_of.len();
    let (frontier, _) = tree.frontiers(m);
    let mut defs: Vec<Vec<usize>> = vec![Vec::new(); words];
    for (b, block) in m.blocks.iter().enumerate() {
        for id in &block.instructions {
            if let Some(s) = slots.get(id)
                && matches!(&m.values[id.index()].op, Op::Mem(a) if a.op == MemOp::Store)
            {
                for w in s.byte / 4..s.byte / 4 + s.dwords {
                    let list = &mut defs[word_of[&w]];
                    if list.last().copied() != Some(b) {
                        list.push(b);
                    }
                }
            }
        }
    }
    let zero = push(m, 0, Ty::U32, Op::Bits(0));
    let mut lists: Vec<Vec<ValueId>> = vec![Vec::new(); n_blocks];
    lists[entry].push(zero);
    let mut phi_at: Vec<Vec<(usize, ValueId)>> = vec![Vec::new(); n_blocks];
    let mut placed = vec![0u32; n_blocks];
    let mut stamp = 0u32;
    let mut work: Vec<usize> = Vec::new();
    for (w, blocks) in defs.iter().enumerate() {
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            placed.fill(0);
            stamp = 1;
        }
        work.clear();
        work.extend(blocks.iter().copied());
        while let Some(b) = work.pop() {
            for &f in &frontier[b] {
                if placed[f] != stamp {
                    placed[f] = stamp;
                    let arms = preds[f].iter().map(|&e| (e, zero)).collect();
                    let phi = push(m, 0, Ty::U32, Op::Phi(arms));
                    phi_at[f].push((w, phi));
                    work.push(f);
                }
            }
        }
    }
    let mut loaded: FxMap<ValueId, ValueId> = FxMap::default();
    for (i, v) in m.values.iter().enumerate() {
        if let Op::Loaded(EffectId(e)) = v.op
            && slots.contains_key(&e)
        {
            loaded.insert(e, ValueId(i as u32));
        }
    }
    let mut walk = Walk {
        cur: vec![zero; words],
        undo: Vec::new(),
        fwd: Forward::new(m.values.len()),
        dead: vec![false; m.values.len()],
        word_of,
        slots,
        loaded,
        phi_at,
        lists,
    };
    let mut stack = vec![(entry, true, 0usize)];
    while let Some((b, enter, mark)) = stack.pop() {
        if !enter {
            for (w, old) in walk.undo.drain(mark..).rev() {
                walk.cur[w] = old;
            }
            continue;
        }
        stack.push((b, false, walk.undo.len()));
        for &c in tree.children[b].iter().rev() {
            stack.push((c, true, 0));
        }
        walk.block(m, b);
    }
    for b in (0..n_blocks).filter(|&b| !tree.dom.reachable(b)) {
        walk.cur.iter_mut().for_each(|v| *v = zero);
        walk.block(m, b);
    }
    for (block, list) in m.blocks.iter_mut().zip(walk.lists.iter_mut()) {
        block.instructions = std::mem::take(list);
    }
    walk.fwd.apply(m);
    super::remove(m, &walk.dead)?;
    m.private_words = 0;
    Ok(true)
}

struct Walk {
    cur: Vec<ValueId>,
    undo: Vec<(usize, ValueId)>,
    fwd: Forward,
    dead: Vec<bool>,
    word_of: FxMap<u32, usize>,
    slots: FxMap<ValueId, Slot>,
    loaded: FxMap<ValueId, ValueId>,
    phi_at: Vec<Vec<(usize, ValueId)>>,
    lists: Vec<Vec<ValueId>>,
}

impl Walk {
    fn set(&mut self, w: usize, v: ValueId) {
        self.undo.push((w, self.cur[w]));
        self.cur[w] = v;
    }

    fn emit(&mut self, m: &mut Module, b: usize, offset: usize, ty: Ty, op: Op) -> ValueId {
        let id = push(m, offset, ty, op);
        self.lists[b].push(id);
        id
    }

    fn block(&mut self, m: &mut Module, b: usize) {
        for i in 0..self.phi_at[b].len() {
            let (w, phi) = self.phi_at[b][i];
            self.lists[b].push(phi);
            self.set(w, phi);
        }
        let original = std::mem::take(&mut m.blocks[b].instructions);
        for id in original {
            let Some(slot) = self.slots.get(&id) else {
                self.lists[b].push(id);
                continue;
            };
            let (first, count) = (slot.byte / 4, slot.dwords);
            let Op::Mem(a) = m.values[id.index()].op.clone() else {
                self.lists[b].push(id);
                continue;
            };
            let offset = m.values[id.index()].offset;
            if a.op == MemOp::Store {
                let mut parts = Vec::new();
                for &d in a.data.as_slice() {
                    self.split(m, b, offset, d, &mut parts);
                }
                let full = konst(m, a.lanes.0) == Some(ones(m.guest));
                let bit = (!full).then(|| {
                    let args = Args::new(&[a.lanes.0]);
                    self.emit(
                        m,
                        b,
                        offset,
                        Ty::BOOL,
                        Op::Mask(super::super::ir::MaskOp::LaneBit, args),
                    )
                });
                for (k, part) in parts.into_iter().enumerate().take(count as usize) {
                    let w = self.word_of[&(first + k as u32)];
                    let value = match bit {
                        None => part,
                        Some(c) => {
                            let old = self.cur[w];
                            self.emit(
                                m,
                                b,
                                offset,
                                Ty::U32,
                                Op::Select {
                                    condition: c,
                                    yes: part,
                                    no: old,
                                },
                            )
                        }
                    };
                    self.set(w, value);
                }
            } else {
                let parts: Vec<ValueId> = (0..count)
                    .map(|k| self.cur[self.word_of[&(first + k)]])
                    .collect();
                if let (Some(ty), Some(&l)) = (a.result, self.loaded.get(&id)) {
                    let built = self.build(m, b, offset, ty, &parts);
                    self.fwd.set_strict(l, built);
                    self.mark(l);
                }
            }
            self.fwd.set_strict(id, a.after.0);
            self.mark(id);
        }
        for (k, e) in m.blocks[b].terminator.edges().enumerate() {
            let edge = EdgeId {
                from: super::super::cfg::BlockId(b),
                successor: k,
            };
            for &(w, phi) in &self.phi_at[e.to.0] {
                if let Op::Phi(arms) = &mut m.values[phi.index()].op
                    && let Some(arm) = arms.iter_mut().find(|(x, _)| *x == edge)
                {
                    arm.1 = self.cur[w];
                }
            }
        }
    }

    fn mark(&mut self, v: ValueId) {
        if let Some(d) = self.dead.get_mut(v.index()) {
            *d = true;
        }
    }

    /// Dwords of `v` as `U32` values, low dword first.
    fn split(&mut self, m: &mut Module, b: usize, at: usize, v: ValueId, out: &mut Vec<ValueId>) {
        let ty = m.values[v.index()].ty;
        match ty {
            Ty::S(Scalar::U32) => out.push(v),
            t if t.bits() == Some(32) => out.push(self.emit(m, b, at, Ty::U32, Op::Bitcast(v))),
            Ty::V(s, n) if s.bits() >= 32 => {
                for index in 0..n {
                    let part = self.emit(m, b, at, Ty::S(s), Op::Extract { value: v, index });
                    self.split(m, b, at, part, out);
                }
            }
            t => {
                let whole = if t == Ty::U64 {
                    v
                } else {
                    self.emit(m, b, at, Ty::U64, Op::Bitcast(v))
                };
                for index in 0..2 {
                    out.push(self.emit(
                        m,
                        b,
                        at,
                        Ty::U32,
                        Op::Extract {
                            value: whole,
                            index,
                        },
                    ));
                }
            }
        }
    }

    /// Inverse of `split`.
    fn build(&mut self, m: &mut Module, b: usize, at: usize, ty: Ty, parts: &[ValueId]) -> ValueId {
        match ty {
            Ty::S(Scalar::U32) => parts[0],
            t if t.bits() == Some(32) => self.emit(m, b, at, t, Op::Bitcast(parts[0])),
            Ty::V(s, n) if s.bits() >= 32 => {
                let per = (s.bits() / 32) as usize;
                let comps = (0..usize::from(n))
                    .map(|i| self.build(m, b, at, Ty::S(s), &parts[i * per..(i + 1) * per]))
                    .collect();
                self.emit(m, b, at, ty, Op::Compose(comps))
            }
            t => {
                let whole = self.emit(m, b, at, Ty::U64, Op::Compose(parts[..2].to_vec()));
                if t == Ty::U64 {
                    whole
                } else {
                    self.emit(m, b, at, t, Op::Bitcast(whole))
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::testkit::*;
    use crate::v2::cfg::Terminator;
    use crate::v2::ir::*;

    fn load(after: ValueId, byte: i32, ty: Ty) -> Op {
        let mut a = private(MemOp::Load, after, byte, EXEC);
        a.result = Some(ty);
        Op::Mem(Box::new(a))
    }

    fn store(after: ValueId, byte: i32, data: ValueId, lanes: ValueId) -> Op {
        let mut a = private(MemOp::Store, after, byte, lanes);
        a.data = Args::new(&[data]);
        Op::Mem(Box::new(a))
    }

    fn export(after: ValueId, data: Vec<ValueId>) -> Op {
        Op::Io(Box::new(IoAccess {
            after: EffectId(after),
            op: IoOp::Export {
                target: ExportTarget::Mrt(0),
                format: ExportFormat::Full32,
                channels: data.len() as u8,
                data,
                done: true,
                valid_mask: true,
                slot: None,
            },
            lanes: ExecMask(EXEC),
            guard: None,
        }))
    }

    fn exported(b: &Build) -> Vec<ValueId> {
        b.m.values
            .iter()
            .find_map(|v| match &v.op {
                Op::Io(io) => match &io.op {
                    IoOp::Export { data, .. } => Some(data.clone()),
                    _ => None,
                },
                _ => None,
            })
            .unwrap()
    }

    /// A spill read before any definition, then a write and a second read.
    fn read_before_write() -> Build {
        let mut b = Build::new(Width::W32);
        b.m.private_words = 4;
        let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
        let e1 = b.add(0, Ty::Effect, load(e0, 8, Ty::F32));
        let first = b.add(0, Ty::F32, Op::Loaded(EffectId(e1)));
        let x = b.add(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let e2 = b.add(0, Ty::Effect, store(e1, 8, x, EXEC));
        let e3 = b.add(0, Ty::Effect, load(e2, 8, Ty::F32));
        let second = b.add(0, Ty::F32, Op::Loaded(EffectId(e3)));
        b.add(0, Ty::Effect, export(e3, vec![first, second]));
        b
    }

    #[test]
    fn promoted_word_phis_follow_slot_value_order() {
        let bytes = [28, 0, 12, 4, 20, 8, 24, 16];
        let mut b = Build::new(Width::W32);
        b.m.private_words = 8;
        let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
        let data: Vec<ValueId> = (0..bytes.len() as u8).map(|k| b.add(0, Ty::U32, Op::Input(Input::UserSgpr(k)))).collect();
        let zero = b.bits(0, Ty::U32, 0);
        let c = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[data[0], zero])));
        let (body, join) = (b.block(), b.block());
        b.term(0, Terminator::If { condition: c, yes: edge(body), no: edge(join) });
        let mut e = b.add(body, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
        for (&byte, &d) in bytes.iter().zip(&data) {
            e = b.add(body, Ty::Effect, store(e, byte, d, EXEC));
        }
        b.term(body, Terminator::Jump(edge(join)));
        let mut tail = b.add(join, Ty::Effect, Op::Phi(vec![(from(0, 1), e0), (from(body, 0), e)]));
        let mut reads = Vec::new();
        for byte in (0..8).map(|w| w * 4) {
            tail = b.add(join, Ty::Effect, load(tail, byte, Ty::U32));
            reads.push(b.add(join, Ty::U32, Op::Loaded(EffectId(tail))));
        }
        b.add(join, Ty::Effect, export(tail, reads));
        let tree = super::Tree::of(&b.m);
        assert!(super::promote(&mut b.m, &tree).expect("promote"));
        let arms: Vec<ValueId> = b.m.blocks[join]
            .instructions
            .iter()
            .filter_map(|&v| match (&b.m.values[v.index()].op, b.m.values[v.index()].ty) {
                (Op::Phi(arms), Ty::S(Scalar::U32)) => arms.iter().find(|(e, _)| e.from.0 == body).map(|&(_, a)| a),
                _ => None,
            })
            .collect();
        assert_eq!(arms.len(), bytes.len(), "one phi per word");
        assert!(arms.is_sorted(), "word phis follow the stores' value order, which the walk emits their copies in: {arms:?}");
    }

    #[test]
    fn f231_initial_zero_is_explicit_before_promotion() {
        let mut b = read_before_write();
        super::model_initial_zero(&mut b.m).unwrap();
        b.m.verify().unwrap();
        let zero_stores: Vec<_> =
            b.m.values
                .iter()
                .filter_map(|v| match &v.op {
                    Op::Mem(a) if a.space == MemSpace::Private && a.op == MemOp::Store => {
                        super::is_zero_init(&b.m, a)
                    }
                    _ => None,
                })
                .collect();
        assert_eq!(zero_stores, [8]);
        let first_load =
            b.m.values
                .iter()
                .find_map(|v| match &v.op {
                    Op::Mem(a) if a.op == MemOp::Load => Some(a.after.0),
                    _ => None,
                })
                .unwrap();
        assert!(matches!(b.op(first_load), Op::Mem(a) if a.op == MemOp::Store));
        super::model_initial_zero(&mut b.m).unwrap();
        let count = b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Store));
        assert_eq!(count, 2, "zero modeling is idempotent");
    }

    #[test]
    fn f231_read_before_definition_is_zero_with_opt_off_and_on() {
        for optional in [false, true] {
            let mut b = read_before_write();
            b.run(optional);
            assert_eq!(b.count(|op| matches!(op, Op::Mem(_))), 0, "spills promoted");
            let data = exported(&b);
            assert_eq!(
                b.op(data[0]),
                &Op::Bits(0),
                "read before definition is zero"
            );
            assert!(matches!(b.op(data[1]), Op::Input(_)));
            assert_eq!(b.m.values[data[0].index()].ty, Ty::F32);
        }
    }

    #[test]
    fn f231_zero_survives_store_elimination_across_branches() {
        let mut b = Build::new(Width::W64);
        b.m.private_words = 2;
        let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
        let cond = b.add(0, Ty::BOOL, Op::Input(Input::UserSgpr(0)));
        let x = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
        let (yes, merge) = (b.block(), b.block());
        b.term(
            0,
            Terminator::If {
                condition: cond,
                yes: edge(yes),
                no: edge(merge),
            },
        );
        b.term(yes, Terminator::Jump(edge(merge)));
        let ey = b.add(yes, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
        let es = b.add(yes, Ty::Effect, store(ey, 4, x, EXEC));
        let em = b.add(
            merge,
            Ty::Effect,
            Op::Phi(vec![(from(0, 1), e0), (from(yes, 0), es)]),
        );
        let el = b.add(merge, Ty::Effect, load(em, 4, Ty::U32));
        let got = b.add(merge, Ty::U32, Op::Loaded(EffectId(el)));
        b.add(merge, Ty::Effect, export(el, vec![got]));
        b.run(true);
        assert_eq!(b.count(|op| matches!(op, Op::Mem(_))), 0);
        let data = exported(&b);
        let &Op::Select { condition, yes: taken, no: skip } = b.op(data[0]) else {
            panic!("expected the promoted branch values, got {:?}", b.op(data[0]));
        };
        assert_eq!(b.op(condition), &Op::Input(Input::UserSgpr(0)));
        assert_eq!(
            b.op(skip),
            &Op::Bits(0),
            "path without a store reads the initial zero"
        );
        assert!(matches!(b.op(taken), Op::Input(Input::UserSgpr(1))));
    }

    #[test]
    fn masked_store_promotes_to_old_value_select() {
        let mut b = Build::new(Width::W64);
        b.m.private_words = 2;
        let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
        let x = b.add(0, Ty::U64, Op::Input(Input::UserSgpr(0)));
        let narrow = b.add(0, Ty::Mask, Op::Mask(MaskOp::FromBits, Args::new(&[x])));
        let v = b.add(0, Ty::F64, Op::Bitcast(x));
        let e1 = b.add(0, Ty::Effect, store(e0, 0, v, narrow));
        let e2 = b.add(0, Ty::Effect, load(e1, 0, Ty::F64));
        let got = b.add(0, Ty::F64, Op::Loaded(EffectId(e2)));
        b.add(0, Ty::Effect, export(e2, vec![got]));
        b.run(false);
        assert_eq!(b.count(|op| matches!(op, Op::Mem(_))), 0);
        // Inactive lanes keep the zero: one old-value select per dword, never elided under a wider reader.
        assert_eq!(b.count(|op| matches!(op, Op::Select { .. })), 2);
    }

    #[test]
    fn promotion_refused_with_dynamic_address_keeps_zero_init() {
        let mut b = Build::new(Width::W32);
        b.m.private_words = 2;
        let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
        let idx = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let mut a = private(MemOp::Load, e0, 0, EXEC);
        a.address = Address::Offset {
            index: None,
            offset: Some(idx),
            soffset: None,
            constant: 0,
        };
        a.result = Some(Ty::U32);
        let e1 = b.add(0, Ty::Effect, Op::Mem(Box::new(a)));
        let got = b.add(0, Ty::U32, Op::Loaded(EffectId(e1)));
        b.add(0, Ty::Effect, export(e1, vec![got]));
        b.run(true);
        let zeros = b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Store));
        assert_eq!(
            zeros, 2,
            "every private word is zeroed when the read is dynamic"
        );
        assert_eq!(
            b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)),
            1
        );
        assert_eq!(b.m.private_words, 2);
    }
}
