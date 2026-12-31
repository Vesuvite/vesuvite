use super::super::super::cfg::Terminator;
use super::super::super::contracts::V2Error;
use super::super::super::ir::{
    Address, DescKind, EffectId, FxMap, MemAccess, MemOp, MemSpace, Module, Op, Scalar, Ty, ValueId,
};
use super::super::gvn::Domain;
use super::super::{Forward, Tree, push, verify};

/// Dword widths a split scalar load may read in one chunk, widest first so ties prefer naturally aligned leading chunks.
const SPLIT_WIDTHS: [u8; 4] = [8, 4, 2, 1];

/// One wide scalar load and the narrower loads its live dwords take.
struct Split {
    block: usize,
    mem: ValueId,
    loaded: Option<ValueId>,
    /// `(first dword, dwords)`, ascending and disjoint; empty when no dword is read.
    chunks: Vec<(u8, u8)>,
    extracts: Vec<(ValueId, u8)>,
}

/// A read-only `u32[8|16]` scalar load's shape, before any use or memory-domain check.
fn wide_scalar_load(a: &MemAccess) -> bool {
    a.space == MemSpace::Scalar && a.op == MemOp::Load && matches!(a.result, Some(Ty::V(Scalar::U32, 8 | 16)))
}

/// Returns `(n_dwords, constant)` when `id` passes all local split-load guards before memory-domain and use checks.
fn eligible_wide_scalar_load(m: &Module, id: ValueId) -> Option<(u8, i32)> {
    let v = &m.values[id.index()];
    let Op::Mem(a) = &v.op else { return None };
    let f = a.flags;
    if !wide_scalar_load(a)
        || v.guard.is_some()
        || a.guard.is_some()
        || v.op.traits().volatile
        || f.glc
        || f.dlc
        || f.tfe
        || f.lwe
        || f.byte
        || f.d16
        || f.non_uniform
        || a.format.is_some()
        || a.sampler.is_some()
        || !a.data.as_slice().is_empty()
    {
        return None;
    }
    let desc = a.descriptor?;
    let Address::Offset { index: None, offset: None, constant, .. } = a.address else { return None };
    if m.values[desc.index()].ty != Ty::Desc(DescKind::Buffer) || constant < 0 {
        return None;
    }
    let Some(Ty::V(_, n)) = a.result else { return None };
    Some((n, constant))
}

fn for_each_control_use(m: &Module, mut f: impl FnMut(ValueId)) {
    for b in &m.blocks {
        f(b.exec.0);
        match &b.terminator {
            Terminator::If { condition: c, .. } | Terminator::Switch { selector: c, .. } => f(*c),
            _ => {}
        }
        for e in b.terminator.edges() {
            f(e.exec.0);
        }
    }
}

/// Narrow each read-only wide scalar load read only through some of its dwords into loads of just those dwords.
#[cfg(test)]
pub(in crate::v2::opt) fn split_scalar_loads(m: &mut Module, tree: &Tree, facts: &mut verify::Facts) -> Result<bool, V2Error> {
    let mut state = super::super::fold::SettleState::new();
    split_scalar_loads_with_state(m, tree, facts, &mut state)
}

pub(in crate::v2::opt) fn split_scalar_loads_with_state(
    m: &mut Module,
    tree: &Tree,
    facts: &mut verify::Facts,
    state: &mut super::super::fold::SettleState,
) -> Result<bool, V2Error> {
    if state.no_wide_scalar_loads() {
        return Ok(false);
    }
    let mut cands: Vec<(usize, ValueId, u8, i32)> = Vec::new();
    for b in (0..m.blocks.len()).filter(|&b| tree.dom.reachable(b)) {
        for &id in &m.blocks[b].instructions {
            if let Some((n, constant)) = eligible_wide_scalar_load(m, id) {
                cands.push((b, id, n, constant));
            }
        }
    }
    if cands.is_empty() {
        // Latch only when zero wide scalar loads exist anywhere in the module, so ineligible loads becoming eligible are never skipped.
        if !m.values.iter().any(|v| matches!(&v.op, Op::Mem(a) if wide_scalar_load(a))) {
            state.set_no_wide_scalar_loads();
        }
        return Ok(false);
    }
    let splits = {
        let writes = state.get_writes(m, tree);
        if writes.has_any_global_buffer_write() {
            return Ok(false);
        }
        cands.retain(|&(_, id, _, _)| {
            let Op::Mem(a) = &m.values[id.index()].op else { return false };
            writes.load_domain(m, None, a) == Domain::Immutable
        });
        if cands.is_empty() {
            return Ok(false);
        }
        plan_splits(m, &cands)
    };
    if splits.is_empty() {
        return Ok(false);
    }
    for s in &splits {
        if s.chunks.len() > 1 {
            facts.split_read(s.block, m.values[s.mem.index()].offset, s.chunks.len() as u32)?;
        }
    }
    let mut fwd = Forward::new(m.values.len());
    let mut dead = vec![false; m.values.len()];
    let mut insert_before: FxMap<ValueId, Vec<ValueId>> = FxMap::default();
    let mut dirty = vec![false; m.blocks.len()];
    for s in splits {
        let (offset, Op::Mem(orig)) = (m.values[s.mem.index()].offset, &m.values[s.mem.index()].op) else {
            unreachable!("planned splits are memory accesses");
        };
        let orig = (**orig).clone();
        let Address::Offset { soffset, constant, .. } = orig.address else {
            unreachable!("planned splits are buffer-relative");
        };
        let (mut after, mut placed, mut loads) = (orig.after.0, Vec::new(), Vec::new());
        for &(start, width) in &s.chunks {
            let ty = if width == 1 { Ty::U32 } else { Ty::V(Scalar::U32, width) };
            let access = MemAccess {
                after: EffectId(after),
                address: Address::Offset { index: None, offset: None, soffset, constant: constant + 4 * i32::from(start) },
                result: Some(ty),
                ..orig.clone()
            };
            let e = push(m, offset, Ty::Effect, Op::Mem(Box::new(access)));
            let l = push(m, offset, ty, Op::Loaded(EffectId(e)));
            placed.extend([e, l]);
            loads.push(l);
            after = e;
        }
        fwd.set_strict(s.mem, after);
        dead[s.mem.index()] = true;
        if let Some(l) = s.loaded {
            dead[l.index()] = true;
        }
        for &(x, index) in &s.extracts {
            let k = s.chunks.iter().position(|&(st, w)| (st..st + w).contains(&index)).expect("every live dword is covered");
            let (start, width) = s.chunks[k];
            if width == 1 {
                fwd.set_strict(x, loads[k]);
                dead[x.index()] = true;
            } else {
                m.values[x.index()].op = Op::Extract { value: loads[k], index: index - start };
            }
        }
        if !placed.is_empty() {
            insert_before.insert(s.mem, placed);
            dirty[s.block] = true;
        }
    }
    for (b, &is_dirty) in dirty.iter().enumerate() {
        if !is_dirty {
            continue;
        }
        let orig = std::mem::take(&mut m.blocks[b].instructions);
        let mut next = Vec::with_capacity(orig.len());
        for id in orig {
            if let Some(placed) = insert_before.remove(&id) {
                next.extend(placed);
            }
            next.push(id);
        }
        m.blocks[b].instructions = next;
    }
    fwd.apply(m);
    dead.resize(m.values.len(), false);
    super::super::remove(m, &dead)?;
    Ok(true)
}

/// Plans splits for all eligible wide scalar loads without building a full module `Users` table.
fn plan_splits(m: &Module, cands: &[(usize, ValueId, u8, i32)]) -> Vec<Split> {
    let k = cands.len();
    const NONE: u32 = u32::MAX;
    let mut mem_idx = vec![NONE; m.values.len()];
    for (ci, &(_, id, _, _)) in cands.iter().enumerate() {
        mem_idx[id.index()] = ci as u32;
    }
    let at = |idx: &[u32], v: ValueId| idx.get(v.index()).filter(|&&ci| ci != NONE).map(|&ci| ci as usize);
    let mut ok = vec![true; k];
    let mut loaded: Vec<Option<ValueId>> = vec![None; k];
    for_each_control_use(m, |v| {
        if let Some(ci) = at(&mem_idx, v) {
            ok[ci] = false;
        }
    });
    // `Module::verify` lets nothing but `Loaded` turn an effect into a value; other effects only order themselves after it.
    for (i, v) in m.values.iter().enumerate() {
        let Op::Loaded(EffectId(e)) = v.op else { continue };
        let Some(ci) = at(&mem_idx, e) else { continue };
        match loaded[ci] {
            None => loaded[ci] = Some(ValueId(i as u32)),
            Some(_) => ok[ci] = false,
        }
    }
    let mut loaded_idx = mem_idx;
    loaded_idx.fill(NONE);
    let mut any_loaded = false;
    for ci in 0..k {
        if !ok[ci] {
            continue;
        }
        if let Some(l) = loaded[ci] {
            if m.values[l.index()].guard.is_some() {
                ok[ci] = false;
            } else {
                loaded_idx[l.index()] = ci as u32;
                any_loaded = true;
            }
        }
    }
    let mut extracts: Vec<Vec<(ValueId, u8)>> = vec![Vec::new(); k];
    let mut live: Vec<u16> = vec![0u16; k];
    if any_loaded {
        for_each_control_use(m, |v| {
            if let Some(ci) = at(&loaded_idx, v) {
                ok[ci] = false;
            }
        });
        for (i, v) in m.values.iter().enumerate() {
            let x = ValueId(i as u32);
            v.for_each_input(|inp| {
                let Some(ci) = at(&loaded_idx, inp) else { return };
                if !ok[ci] {
                    return;
                }
                let n = cands[ci].2;
                if let Op::Extract { value, index } = v.op
                    && value == inp
                    && index < n
                    && v.guard.is_none()
                {
                    if extracts[ci].last() != Some(&(x, index)) {
                        live[ci] |= 1 << index;
                        extracts[ci].push((x, index));
                    }
                } else {
                    ok[ci] = false;
                }
            });
        }
        let mut extract_idx: FxMap<ValueId, usize> = FxMap::default();
        for ci in 0..k {
            if ok[ci] {
                for &(x, _) in &extracts[ci] {
                    extract_idx.insert(x, ci);
                }
            }
        }
        if !extract_idx.is_empty() {
            for v in &m.values {
                if !matches!(v.op, Op::Descriptor(_) | Op::DescriptorPhi(_)) {
                    continue;
                }
                v.for_each_input(|inp| {
                    if let Some(&ci) = extract_idx.get(&inp) {
                        ok[ci] = false;
                    }
                });
            }
        }
    }
    let mut out = Vec::new();
    for ci in 0..k {
        if !ok[ci] {
            continue;
        }
        let (block, mem, n, constant) = cands[ci];
        let chunks = if live[ci] == 0 {
            Vec::new()
        } else {
            let Some(c) = cover(live[ci], n) else { continue };
            c
        };
        let end = |&(start, width): &(u8, u8)| i64::from(constant) + 4 * (i64::from(start) + i64::from(width));
        if chunks.iter().any(|c| end(c) > i64::from(i32::MAX)) {
            continue;
        }
        out.push(Split {
            block,
            mem,
            loaded: loaded[ci],
            chunks,
            extracts: std::mem::take(&mut extracts[ci]),
        });
    }
    out
}

/// Fewest-dword (then fewest-chunk) `SPLIT_WIDTHS` chunks in `0..n` covering `live`, if that reads under `n` dwords.
fn cover(live: u16, n: u8) -> Option<Vec<(u8, u8)>> {
    let n = usize::from(n);
    let mut best = vec![(0u32, 0u32); n + 1];
    let mut pick = vec![0u8; n + 1];
    for i in (0..n).rev() {
        if live >> i & 1 == 0 {
            best[i] = best[i + 1];
            continue;
        }
        let mut cur: Option<((u32, u32), u8)> = None;
        for w in SPLIT_WIDTHS.into_iter().filter(|&w| i + usize::from(w) <= n) {
            let (dwords, chunks) = best[i + usize::from(w)];
            let cost = (dwords + u32::from(w), chunks + 1);
            if cur.is_none_or(|(c, _)| cost < c) {
                cur = Some((cost, w));
            }
        }
        let (cost, w) = cur?;
        best[i] = cost;
        pick[i] = w;
    }
    if best[0].0 >= n as u32 {
        return None;
    }
    let (mut chunks, mut i) = (Vec::new(), 0);
    while i < n {
        match pick[i] {
            0 => i += 1,
            w => {
                chunks.push((i as u8, w));
                i += usize::from(w);
            }
        }
    }
    Some(chunks)
}
