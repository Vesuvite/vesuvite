use super::super::cfg::Dominance;
use super::super::ir::{FxMap, MaskOp};
use super::super::lift_io::AbiReg;
use super::admit::{Reg, Want, mask_const, narrow};
use super::lifter_scan::Lifter;
use super::masks::{self, Upper};
use super::regions::{self, Kind, Term};
use super::ssa_types::{
    AFill, ATy, Av, Expr, Node, Placement, Slot, Ssa, Survey, Var, var_key,
};
use crate::gfx10;

impl<'a> Lifter<'a> {
    fn var_aty(var: Var) -> ATy {
        match var {
            Var::Vcc | Var::Exec => ATy::Mask,
            Var::Scc | Var::Flag(_) => ATy::Bool,
            Var::S(_) | Var::V(_) => ATy::Data(1),
        }
    }

    fn entry_value(&mut self, var: Var) -> Av {
        if let Some(n) = self.entry_nodes.get(var) {
            return n;
        }
        let n = match var {
            Var::Exec => self.entry_exec,
            Var::Vcc => self.konst(0, ATy::Mask),
            Var::Scc | Var::Flag(_) => self.konst(0, ATy::Bool),
            Var::S(124) => self.node(Node::Entry(AbiReg::M0), ATy::Data(1), None),
            Var::S(s) => self.node(Node::Entry(AbiReg::Sgpr(u16::from(s))), ATy::Data(1), None),
            Var::V(v) => self.node(Node::Entry(AbiReg::Vgpr(v)), ATy::Data(1), None),
        };
        self.entry_nodes.insert(var, n);
        n
    }

    /// The variable's value in `b` at this point; during the survey, a placeholder recorded as an upward-exposed read.
    pub(super) fn read(&mut self, b: usize, var: Var) -> Slot {
        debug_assert_eq!(b, self.cur.active);
        if let Some(s) = self.cur.get_active(var) {
            return s;
        }
        let s = match &mut self.ssa {
            Ssa::Survey(sv) => {
                sv.ue.insert(sv.space, b, var);
                let p = self.node(Node::Phi { block: b }, Self::var_aty(var), None);
                Slot { node: p, dword: 0 }
            }
            Ssa::Placed(pl) => {
                if !pl.seen.reads(b, var) {
                    pl.miss.get_or_insert(b);
                }
                self.entry_of(b, var)
            }
        };
        let id = self.cur.id(var);
        self.cur.put_read(id, s);
        s
    }

    /// A register write; the survey records it, the placed pass checks the survey saw it.
    pub(super) fn set(&mut self, b: usize, var: Var, s: Slot) {
        debug_assert_eq!(b, self.cur.active);
        match &mut self.ssa {
            Ssa::Survey(sv) => {
                sv.defs.insert(sv.space, b, var);
            }
            Ssa::Placed(pl) => {
                if !pl.seen.writes(b, var) {
                    pl.miss.get_or_insert(b);
                }
            }
        }
        let id = self.cur.id(var);
        self.cur.put_write(id, s);
    }

    /// The value entering `b`: its placed phi, else the value leaving its immediate dominator.
    fn entry_of(&mut self, b: usize, var: Var) -> Slot {
        let id = self.cur.id(var);
        if !matches!(self.ssa, Ssa::Placed(_)) {
            return Slot {
                node: self.entry_value(var),
                dword: 0,
            };
        }
        let mut walked = std::mem::take(&mut self.walked_scratch);
        walked.clear();
        let found = {
            let Ssa::Placed(pl) = &mut self.ssa else {
                unreachable!();
            };
            let mut x = b;
            loop {
                if let Some(&p) = pl.phi_at.get(&(x, var)) {
                    break Some(Slot { node: p, dword: 0 });
                }
                let Some(d) = pl.idom[x] else { break None };
                if !pl.done[d] {
                    pl.miss.get_or_insert(d);
                }
                if let Some(s) = self.cur.get_written_id(d, id) {
                    break Some(s);
                }
                if let Some(&s) = self.cur.memo.get(&(d, id)) {
                    break Some(s);
                }
                walked.push(d);
                x = d;
            }
        };
        let found = found.unwrap_or_else(|| Slot {
            node: self.entry_value(var),
            dword: 0,
        });
        for &d in &walked {
            self.cur.memo.insert((d, id), found);
        }
        self.walked_scratch = walked;
        found
    }

    /// Phis at the iterated dominance frontier of each variable's writes where it is live (pruned SSA).
    pub(super) fn place(&mut self, seen: Survey) {
        let n = self.layout.blocks.len();
        let dom = Dominance::new(&self.layout, 0);
        let frontier = dom.frontiers(&self.layout);
        let has_sets = !self.layout.sets.is_empty();
        let mut routed: Vec<Option<Option<Vec<usize>>>> = if has_sets { vec![None; n] } else { Vec::new() };
        // Flags the layout settles take no register phis below.
        let inputs = if has_sets { self.layout.flag_inputs() } else { None };
        let space = seen.space;
        let mut dense: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
        dense.resize_with(space.len(), Default::default);
        let mut extra: Vec<(Var, bool, usize)> = Vec::new();
        for (sets, is_def) in [(&seen.defs, true), (&seen.ue, false)] {
            sets.each(n, |b, id| match id {
                Ok(id) if is_def => dense[id].0.push(b),
                Ok(id) => dense[id].1.push(b),
                Err(Var::Flag(_)) if inputs.is_some() => {}
                Err(var) => extra.push((var, is_def, b)),
            });
        }
        let mut order: Vec<(Var, (Vec<usize>, Vec<usize>))> = dense
            .into_iter()
            .enumerate()
            .filter(|(_, (defs, ues))| !defs.is_empty() && !ues.is_empty())
            .map(|(id, lists)| (space.var(id), lists))
            .collect();
        if !extra.is_empty() {
            extra.sort_unstable_by_key(|&(var, is_def, b)| (var_key(var), !is_def, b));
            for (var, is_def, b) in extra {
                match order.last_mut() {
                    Some((v, lists)) if *v == var => {
                        if is_def { lists.0.push(b) } else { lists.1.push(b) }
                    }
                    _ if is_def => order.push((var, (vec![b], Vec::new()))),
                    _ => order.push((var, (Vec::new(), vec![b]))),
                }
            }
            order.retain(|(_, (defs, ues))| !defs.is_empty() && !ues.is_empty());
            order.sort_by_key(|(v, _)| var_key(*v));
        }
        let mut live = vec![0u32; n];
        let mut defined = vec![0u32; n];
        let mut idf = vec![0u32; n];
        let mut phi_at = FxMap::default();
        let mut placed = Vec::new();
        if let Some(inputs) = inputs {
            order.retain(|(var, _)| !matches!(var, Var::Flag(_)));
            let mut keys: Vec<_> = inputs.keys().copied().collect();
            keys.sort_unstable();
            for (b, f) in keys {
                let var = Var::Flag(f);
                let node = match inputs[&(b, f)] {
                    regions::FlagInput::Constant(value) => self.konst(u64::from(value), ATy::Bool),
                    regions::FlagInput::Mixed if self.preds[b].len() == 1 => continue,
                    regions::FlagInput::Mixed => {
                        let p = self.node(Node::Phi { block: b }, ATy::Bool, None);
                        let dead = self.preds[b]
                            .iter()
                            .map(|e| {
                                let from = e.from.0;
                                !seen.writes(from, var) && !inputs.contains_key(&(from, f))
                            })
                            .collect();
                        placed.push((p, b, var, dead));
                        p
                    }
                };
                phi_at.insert((b, var), node);
            }
        }
        let mut work = Vec::new();
        for (stamp, (var, (defs, ues))) in order.into_iter().enumerate() {
            let stamp = stamp as u32 + 1;
            for &b in &defs {
                defined[b] = stamp;
            }
            work.clear();
            for &x in &ues {
                live[x] = stamp;
                work.push(x);
            }
            while let Some(x) = work.pop() {
                for e in &self.preds[x] {
                    let p = e.from.0;
                    if live[p] != stamp && defined[p] != stamp {
                        live[p] = stamp;
                        work.push(p);
                    }
                }
            }
            let prunable = has_sets && matches!(var, Var::S(_) | Var::V(_) | Var::Vcc | Var::Scc);
            work.clear();
            work.extend_from_slice(&defs);
            while let Some(d) = work.pop() {
                for &f in &frontier[d] {
                    if idf[f] == stamp {
                        continue;
                    }
                    idf[f] = stamp;
                    work.push(f);
                    if live[f] != stamp {
                        continue;
                    }
                    let dead: Vec<bool> = self.preds[f]
                        .iter()
                        .map(|e| {
                            if !prunable {
                                return false;
                            }
                            let from = e.from.0;
                            let entry = routed[from].get_or_insert_with(|| self.routed(from));
                            entry.as_ref().is_some_and(|ts| ts.iter().all(|&t| live[t] != stamp))
                        })
                        .collect();
                    let p = self.node(Node::Phi { block: f }, Self::var_aty(var), None);
                    phi_at.insert((f, var), p);
                    placed.push((p, f, var, dead));
                }
            }
        }
        self.ssa = Ssa::Placed(Placement {
            idom: (0..n).map(|b| dom.idom(b)).collect(),
            phi_at,
            placed,
            seen,
            done: vec![false; n],
            miss: None,
        });
    }

    /// The blocks reading registers that a dispatch-flag assignment at `b` routes to, through code-free synthetic blocks.
    fn routed(&self, b: usize) -> Option<Vec<usize>> {
        const STEPS: usize = 256;
        let Kind::Set(s) = self.layout.blocks[b].kind else {
            return None;
        };
        let mut out = Vec::new();
        let mut work: Vec<(usize, Vec<(u32, bool)>)> = self.layout.blocks[b]
            .term
            .targets()
            .map(|t| (t, self.layout.sets[s].clone()))
            .collect();
        let mut steps = 0;
        while let Some((x, mut known)) = work.pop() {
            steps += 1;
            if steps > STEPS {
                return None;
            }
            let lb = self.layout.blocks[x];
            match lb.kind {
                Kind::Guest(_) => {
                    if !out.contains(&x) {
                        out.push(x);
                    }
                }
                Kind::Return => {}
                Kind::Dispatch(f) => {
                    let Term::If { yes, no } = lb.term else {
                        return None;
                    };
                    match known.iter().rev().find(|k| k.0 == f) {
                        Some(&(_, v)) => work.push((if v { yes } else { no }, known)),
                        None => {
                            work.push((yes, known.clone()));
                            work.push((no, known));
                        }
                    }
                }
                Kind::Set(s2) => {
                    known.extend_from_slice(&self.layout.sets[s2]);
                    work.extend(lb.term.targets().map(|t| (t, known.clone())));
                }
                Kind::LoopHead | Kind::Continue | Kind::Break | Kind::Merge => {
                    work.extend(lb.term.targets().map(|t| (t, known.clone())));
                }
            }
        }
        Some(out)
    }

    /// Phi arms from each predecessor's outgoing value, or zero on a dispatch edge that routes where the variable is dead.
    pub(super) fn fill_phis(&mut self) {
        self.cur.memo.clear();
        self.cur.memo.shrink_to_fit();
        let Ssa::Placed(pl) = &mut self.ssa else {
            return;
        };
        let placed = std::mem::take(&mut pl.placed);
        if placed.is_empty() {
            return;
        }
        let n = self.layout.blocks.len();
        let mut end_stamp = vec![0u32; n];
        let mut end_val = vec![Slot { node: 0, dword: 0 }; n];
        let mut stamp = 0u32;
        let mut cur_var: Option<(Var, u32)> = None;
        let mut walked = Vec::new();
        for (p, f, var, dead) in placed {
            let var_id = match cur_var {
                Some((v, id)) if v == var => id,
                _ => {
                    stamp += 1;
                    let id = self.cur.id(var);
                    cur_var = Some((var, id));
                    id
                }
            };
            let n_preds = self.preds[f].len();
            let mut arms = Vec::with_capacity(n_preds);
            for k in 0..n_preds {
                let from = self.preds[f][k].from.0;
                let slot = if dead[k] {
                    Slot {
                        node: self.konst(0, Self::var_aty(var)),
                        dword: 0,
                    }
                } else {
                    walked.clear();
                    let mut x = from;
                    let found = loop {
                        if end_stamp[x] == stamp {
                            break Some(end_val[x]);
                        }
                        if let Some(s) = self.cur.get_written_id(x, var_id) {
                            end_stamp[x] = stamp;
                            end_val[x] = s;
                            break Some(s);
                        }
                        let Ssa::Placed(pl) = &self.ssa else {
                            unreachable!();
                        };
                        if let Some(&phi) = pl.phi_at.get(&(x, var)) {
                            let s = Slot { node: phi, dword: 0 };
                            end_stamp[x] = stamp;
                            end_val[x] = s;
                            break Some(s);
                        }
                        walked.push(x);
                        let Some(d) = pl.idom[x] else {
                            break None;
                        };
                        x = d;
                    };
                    let s = found.unwrap_or_else(|| Slot {
                        node: self.entry_value(var),
                        dword: 0,
                    });
                    for &w in &walked {
                        end_stamp[w] = stamp;
                        end_val[w] = s;
                    }
                    s
                };
                arms.push(slot);
            }
            self.phis.insert(p, arms);
        }
    }

    /// Remove phis whose arms other than themselves all agree.
    pub(super) fn trivial(&mut self) {
        let mut active: Vec<Av> = self.phis.keys().copied().collect();
        active.sort_unstable();
        let mut next = Vec::with_capacity(active.len());
        loop {
            let mut changed = false;
            next.clear();
            for &p in &active {
                if self.aliased(p).is_some() {
                    continue;
                }
                let me = Slot { node: p, dword: 0 };
                let mut same = None;
                let mut trivial = true;
                let mut has_phi_arm = false;
                for &a in &self.phis[&p] {
                    let a = self.resolve(a);
                    if a == me {
                        continue;
                    }
                    if matches!(self.nodes[a.node as usize], Node::Phi { .. }) {
                        has_phi_arm = true;
                    }
                    if Some(a) == same {
                        continue;
                    }
                    if same.is_some() {
                        trivial = false;
                        if has_phi_arm {
                            break;
                        }
                    } else {
                        same = Some(a);
                    }
                }
                if trivial && let Some(s) = same {
                    if self.alias.is_empty() {
                        self.alias.resize(self.nodes.len(), None);
                    }
                    self.alias[p as usize] = Some(s);
                    changed = true;
                } else if has_phi_arm {
                    next.push(p);
                }
            }
            if !changed {
                break;
            }
            std::mem::swap(&mut active, &mut next);
        }
    }

    fn aliased(&self, node: Av) -> Option<Slot> {
        self.alias.get(node as usize).copied().flatten()
    }

    pub(super) fn resolve(&self, mut s: Slot) -> Slot {
        while let Some(t) = self.aliased(s.node) {
            s = Slot {
                node: t.node,
                dword: t.dword + s.dword,
            };
        }
        s
    }

    pub(super) fn mask_slots(&mut self, b: usize, var: Var) -> Vec<Slot> {
        let s = self.read(b, var);
        (0..self.lanes_dw)
            .map(|d| Slot {
                node: s.node,
                dword: d,
            })
            .collect()
    }

    /// SGPR code → (variable, mask dword) or `None` for `null`.
    fn sreg(&self, code: u16) -> Result<Option<(Var, Option<u8>)>, &'static str> {
        Ok(Some(match code {
            106 => (Var::Vcc, Some(0)),
            107 if self.w64 => (Var::Vcc, Some(1)),
            126 => (Var::Exec, Some(0)),
            127 if self.w64 => (Var::Exec, Some(1)),
            125 => return Ok(None),
            108..=123 => return Err("trap temporary register"),
            0..=105 | 107 | 124 | 127 => (Var::S(code as u8), None),
            _ => return Err("scalar register out of range"),
        }))
    }

    pub(super) fn read_reg_into(
        &mut self,
        b: usize,
        op: gfx10::Operand,
        out: &mut Vec<Slot>,
    ) -> Result<(), &'static str> {
        out.clear();
        match op {
            gfx10::Operand::Scalar { code, dwords } => {
                out.reserve(usize::from(dwords));
                for k in 0..u16::from(dwords) {
                    out.push(match self.sreg(u16::from(code) + k)? {
                        Some((var, Some(d))) => Slot {
                            node: self.read(b, var).node,
                            dword: d,
                        },
                        Some((var, None)) => self.read(b, var),
                        None => Slot {
                            node: self.konst(0, ATy::Data(1)),
                            dword: 0,
                        },
                    });
                }
            }
            gfx10::Operand::Vector { reg, dwords } => {
                out.reserve(usize::from(dwords));
                for k in 0..u16::from(dwords) {
                    let r = u16::from(reg) + k;
                    if r > 255 {
                        return Err("vector register out of range");
                    }
                    out.push(self.read(b, Var::V(r)));
                }
            }
            _ => return Err("register operand expected"),
        }
        Ok(())
    }

    pub(super) fn read_reg(&mut self, b: usize, op: gfx10::Operand) -> Result<Vec<Slot>, &'static str> {
        let mut out = Vec::new();
        self.read_reg_into(b, op, &mut out)?;
        Ok(out)
    }

    pub(super) fn write_reg(
        &mut self,
        b: usize,
        site: usize,
        op: gfx10::Operand,
        node: Av,
    ) -> Result<(), &'static str> {
        let aty = self.atys[node as usize];
        match op {
            gfx10::Operand::Scalar { code, dwords } => {
                let mut mask_writes: [[Option<u8>; 2]; 2] = [[None; 2]; 2];
                let mut touched = [false; 2];
                for k in 0..dwords {
                    match self.sreg(u16::from(code) + u16::from(k))? {
                        Some((var, Some(d))) => {
                            let idx = usize::from(var == Var::Exec);
                            mask_writes[idx][usize::from(d)] = Some(k);
                            touched[idx] = true;
                        }
                        Some((var, None)) => {
                            self.set(b, var, Slot { node, dword: k });
                        }
                        None => {}
                    }
                }
                for (idx, var) in [(0, Var::Vcc), (1, Var::Exec)] {
                    if !touched[idx] {
                        continue;
                    }
                    let mw = mask_writes[idx];
                    let whole = aty == ATy::Mask
                        && (0..self.lanes_dw).all(|d| mw[usize::from(d)] == Some(d));
                    if whole {
                        self.set(b, var, Slot { node, dword: 0 });
                        continue;
                    }
                    let old = self.read(b, var);
                    let dw: Vec<Slot> = (0..self.lanes_dw)
                        .map(|d| match mw[usize::from(d)] {
                            Some(k) => Slot { node, dword: k },
                            None => Slot {
                                node: old.node,
                                dword: d,
                            },
                        })
                        .collect();
                    let expr = Expr::FromBits(Box::new(Expr::Read(dw, Want::Data)));
                    let w = self.sites[site].window;
                    let local = self.node(Node::Local { expr }, ATy::Mask, w);
                    self.sites[site].locals.push(local);
                    self.set(
                        b,
                        var,
                        Slot {
                            node: local,
                            dword: 0,
                        },
                    );
                }
                Ok(())
            }
            gfx10::Operand::Vector { reg, dwords } => {
                for k in 0..dwords {
                    let r = u16::from(reg) + u16::from(k);
                    if r > 255 {
                        return Err("vector register out of range");
                    }
                    self.set(b, Var::V(r), Slot { node, dword: k });
                }
                Ok(())
            }
            _ => Err("register operand expected"),
        }
    }

    /// `s_getpc_b64 s[d:d+1]`: the opaque program counter of the next instruction, into plain SGPRs.
    pub(super) fn getpc(&mut self, b: usize, i: usize) -> Result<(), &'static str> {
        let Some(gfx10::Fields::Sop {
            dst: Some(gfx10::Operand::Scalar { code, dwords: 2 }),
            ..
        }) = self.fields.get(i)
        else {
            return Err("s_getpc_b64 form");
        };
        let code = u16::from(*code);
        let mut vars = [Var::Scc; 2];
        for (k, var) in vars.iter_mut().enumerate() {
            match self.sreg(code + k as u16)? {
                Some((v @ Var::S(_), None)) => *var = v,
                _ => return Err("s_getpc_b64 into a special register"),
            }
        }
        let pc = (self.code[i].offset + 4) as u32;
        let node = self.node(Node::Pc(pc), ATy::Data(2), None);
        for (k, var) in vars.into_iter().enumerate() {
            self.set(b, var, Slot { node, dword: k as u8 });
        }
        Ok(())
    }

    pub(super) fn poison(&mut self, b: usize, op: Option<gfx10::Operand>, scc: bool, why: &'static str) {
        if let Some(gfx10::Operand::Scalar { code, dwords }) = op {
            let p = self.node(Node::Poison(why), ATy::Data(dwords), None);
            for k in 0..dwords {
                if let Ok(Some((var @ Var::S(_), None))) = self.sreg(u16::from(code) + u16::from(k))
                {
                    self.set(b, var, Slot { node: p, dword: k });
                }
            }
        }
        if scc {
            let s = self.node(Node::Poison(why), ATy::Bool, None);
            self.set(b, Var::Scc, Slot { node: s, dword: 0 });
        }
    }

    /// A 32-bit EXEC op on Wave64 touches EXEC_LO only; a 64-bit one on Wave32 sees EXEC_HI as 0 and drops it (v1's `lower_cross_width_exec_extras`).
    pub(super) fn cross_exec(
        &mut self,
        b: usize,
        site: usize,
        exec: Slot,
        (op, exec_first, wrexec): (MaskOp, bool, bool),
        (dst, src): (Option<gfx10::Operand>, gfx10::Operand),
        targets: &mut [Reg],
    ) -> Result<(), &'static str> {
        let order = |s: Expr, old: Expr| if exec_first { vec![old, s] } else { vec![s, old] };
        let exec_lo = self.mask_slots(b, Var::Exec)[0];
        let dst = dst.filter(|d| !matches!(d, gfx10::Operand::Scalar { code: gfx10::NULL, .. }));
        let dword = |l: &mut Self, bits: u32| Slot { node: l.konst(u64::from(bits), ATy::Data(1)), dword: 0 };
        if self.w64 {
            let (s_hi, e_hi) = masks::zero_upper(op, exec_first).ok_or("unsupported cross-width EXEC op")?;
            let s = match src {
                gfx10::Operand::Scalar { .. } => {
                    let lo = self.read_reg(b, narrow(src, 1))?[0];
                    Expr::Read(vec![lo, dword(self, s_hi)], Want::Mask)
                }
                f => {
                    let lo = mask_const(f, false).ok_or("unsupported lane mask constant")?;
                    Expr::Const(lo | u64::from(s_hi) << 32, ATy::Mask)
                }
            };
            let old = Expr::Read(vec![exec_lo, dword(self, e_hi)], Want::Mask);
            self.sites[site].fills = vec![(0, AFill::Mask(op, order(s, old))), (1, AFill::Any(0))];
            targets[0] = Reg::Op(gfx10::Operand::Scalar { code: 126, dwords: 1 });
            let first = self.write_defs(b, site, targets, exec)?;
            if let Some(d) = dst {
                let keep = if wrexec {
                    first.ok_or("cross-width EXEC destination")?
                } else {
                    exec_lo.node
                };
                self.write_reg(b, site, d, keep)?;
            }
            return Ok(());
        }
        let (s, hi) = match src {
            gfx10::Operand::Scalar { code, .. } => {
                let lo = self.read_reg(b, narrow(src, 1))?;
                let hi = if code == 126 {
                    Expr::Const(0, ATy::Data(1))
                } else {
                    let pair = gfx10::Operand::Scalar { code: code + 1, dwords: 1 };
                    Expr::Read(self.read_reg(b, pair)?, Want::Data)
                };
                (Expr::Read(lo, Want::Mask), hi)
            }
            f => {
                let k = mask_const(f, true).ok_or("unsupported lane mask constant")?;
                (Expr::Const(k & u64::from(u32::MAX), ATy::Mask), Expr::Const(k >> 32, ATy::Data(1)))
            }
        };
        let upper = masks::upper(op, exec_first).ok_or("unsupported cross-width EXEC op")?;
        let scc = match upper {
            Upper::Zero => AFill::Any(0),
            _ => AFill::AnyOr { mask: 0, upper, hi: hi.clone() },
        };
        self.sites[site].fills = vec![(0, AFill::Mask(op, order(s, Expr::Read(vec![exec_lo], Want::Mask)))), (1, scc)];
        let first = self.write_defs(b, site, targets, exec)?;
        let Some(d @ gfx10::Operand::Scalar { code, .. }) = dst else {
            return dst.map_or(Ok(()), |_| Err("cross-width EXEC destination"));
        };
        let keep = if wrexec {
            first.ok_or("cross-width EXEC destination")?
        } else {
            exec_lo.node
        };
        self.write_reg(b, site, narrow(d, 1), keep)?;
        let high = if !wrexec || matches!(code, 106 | 126) || upper == Upper::Zero {
            self.konst(0, ATy::Data(1))
        } else if upper == Upper::Src {
            let w = self.sites[site].window;
            let local = self.node(Node::Local { expr: hi }, ATy::Data(1), w);
            self.sites[site].locals.push(local);
            local
        } else {
            return Err("cross-width EXEC destination");
        };
        self.write_reg(b, site, gfx10::Operand::Scalar { code: code + 1, dwords: 1 }, high)
    }

    pub(super) fn use_expr(&mut self, b: usize, reg: Reg, want: Want) -> Result<Expr, &'static str> {
        let slots = match reg {
            Reg::Op(op) => self.read_reg(b, op)?,
            Reg::Scc => vec![self.read(b, Var::Scc)],
            Reg::Exec => self.mask_slots(b, Var::Exec),
            Reg::Vcc => self.mask_slots(b, Var::Vcc),
            Reg::M0 => vec![self.read(b, Var::S(124))],
            Reg::None => return Err("operand without a register"),
        };
        if want == Want::Mask && slots.len() != usize::from(self.lanes_dw) {
            return Err("lane mask operand of the wrong width");
        }
        Ok(Expr::Read(slots, want))
    }

    /// A mask operand of an A-filled EXEC op: a register read or a constant at guest width.
    pub(super) fn mask_operand(&mut self, b: usize, f: gfx10::Operand) -> Result<Expr, &'static str> {
        if let gfx10::Operand::Scalar { .. } = f {
            return self.use_expr(b, Reg::Op(f), Want::Mask);
        }
        let bits = mask_const(f, self.w64).ok_or("unsupported lane mask constant")?;
        Ok(Expr::Const(bits, ATy::Mask))
    }

}
