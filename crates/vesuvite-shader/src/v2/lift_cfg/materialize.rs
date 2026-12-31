use super::super::cfg::{Block, BlockId, Edge, Terminator};
use super::super::contracts::{Phase, Refusal, V2Error};
use super::super::ir::{
    Args, CmpOp, EffectId, ExecMask, FxMap, IntOp, Interface, Invalid, MaskOp, Module, Op,
    SysValue, Ty, ValueId, Width,
};
use super::EntryValues;
use super::admit::{Owner, Want};
use super::lifter_exec::code_consts;
use super::lifter_scan::Lifter;
use super::masks::{Cond, ModeLat as Lat, Upper};
use super::refused;
use super::regions::Term;
use super::skeleton::{SiteSpec, Skeleton, Use, data_ty, dword_vec};
use super::ssa_types::{AFill, ATy, Av, Branch, Expr, Index, IndexPart, New, Node, PSite, Slot};
use crate::{StageIo, gfx10};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum View {
    Extract(u8),
    Half(bool),
    ToBits,
    FromBits,
    Any,
    LaneBit,
}

/// Phase two: materialize the abstract SSA as a skeleton with reserved slots.
pub(super) struct Mat<'a> {
    l: &'a Lifter<'a>,
    sk: Skeleton,
    entry: &'a dyn EntryValues,
    vals: Vec<Option<ValueId>>,
    views: FxMap<(ValueId, View), ValueId>,
    consts: FxMap<(u64, Ty), ValueId>,
    phi_todo: Vec<Av>,
    entry_exec: ValueId,
    at: usize,
    /// M0 index fields extracted at an instruction offset, shared by its candidates.
    index_fields: FxMap<(usize, Slot, IndexPart), ValueId>,
    last_lane_bit: Option<(ValueId, ValueId)>,
    pre_scratch: Vec<ValueId>,
}

impl<'a> Mat<'a> {
    /// `fields` are the lifter's decoded fields, moved out of it into `sk.code`; `Mat` reads them via `sk.code`.
    pub(super) fn run(
        l: &'a Lifter<'a>,
        fields: Vec<gfx10::Fields>,
        entry: &'a dyn EntryValues,
    ) -> Result<Skeleton, V2Error> {
        let native = l.native;
        let (workgroup_size, lds_bytes) = match &native.io {
            StageIo::Cs(cs) => (Some(cs.threads), cs.lds_bytes()),
            StageIo::Ms(ms) => (Some([ms.threads, 1, 1]), ms.lds_bytes),
            _ => (None, 0),
        };
        let placeholder = ExecMask(ValueId(0));
        let module = Module {
            stage: native.stage,
            guest: if l.w64 { Width::W64 } else { Width::W32 },
            entry: BlockId(0),
            blocks: l
                .layout
                .blocks
                .iter()
                .map(|_| Block::new(placeholder, Vec::new(), Terminator::Return))
                .collect(),
            values: Vec::with_capacity(l.nodes.len() + l.layout.blocks.len()),
            regions: l.layout.regions.clone(),
            workgroup_size,
            lds_bytes,
            private_words: 0,
            code_consts: code_consts(l),
            interface: Interface::default(),
        };
        let code = l.code.iter().cloned().zip(fields).collect();
        let mut sk = Skeleton::new(module, code);
        sk.sites.reserve(l.sites.len());
        let mut m = Mat {
            l,
            sk,
            entry,
            vals: vec![None; l.nodes.len()],
            views: FxMap::default(),
            consts: FxMap::default(),
            phi_todo: Vec::new(),
            entry_exec: ValueId(0),
            at: 0,
            index_fields: FxMap::default(),
            last_lane_bit: None,
            pre_scratch: Vec::new(),
        };
        m.entry_exec = m.entry_push(Ty::Mask, Op::EntryExec);
        let entry_effect = m.entry_push(Ty::Effect, Op::EntryEffect);
        let nblocks = l.layout.blocks.len();
        let mut token: Vec<ValueId> = vec![entry_effect; nblocks];
        for (b, t) in token.iter_mut().enumerate().skip(1) {
            let phi = m.sk.value(0, Ty::Effect, Op::Phi(Vec::new()));
            m.sk.module.blocks[b].instructions.push(phi);
            *t = phi;
        }
        let eff_phi = token.clone();
        for (k, ps) in l.sites.iter().enumerate() {
            m.at = l.code[ps.inst].offset;
            m.site(k, ps, &mut token)?;
        }
        m.terminators(&token, &eff_phi)?;
        while let Some(p) = m.phi_todo.pop() {
            m.phi_arms(p)?;
        }
        Ok(m.sk)
    }

    fn entry_push(&mut self, ty: Ty, op: Op) -> ValueId {
        let v = self.sk.value(0, ty, op);
        self.sk.module.blocks[0].instructions.push(v);
        v
    }

    fn ty(&self, aty: ATy) -> Ty {
        match aty {
            ATy::Mask => Ty::Mask,
            ATy::Bool => Ty::BOOL,
            ATy::Data(n) => data_ty(n),
        }
    }

    fn guest_int(&self) -> Ty {
        if self.l.w64 { Ty::U64 } else { Ty::U32 }
    }

    fn konst(&mut self, bits: u64, ty: Ty) -> ValueId {
        if let Some(&v) = self.consts.get(&(bits, ty)) {
            return v;
        }
        let v = self.entry_push(ty, Op::Bits(bits));
        self.consts.insert((bits, ty), v);
        v
    }

    fn view(&mut self, src: ValueId, view: View) -> ValueId {
        if view == View::LaneBit
            && let Some((k, v)) = self.last_lane_bit
            && k == src
        {
            return v;
        }
        if let Some(&v) = self.views.get(&(src, view)) {
            if view == View::LaneBit {
                self.last_lane_bit = Some((src, v));
            }
            return v;
        }
        let (ty, op) = match view {
            View::Extract(index) => (Ty::U32, Op::Extract { value: src, index }),
            View::Half(high) => (Ty::U32, Op::Mask(MaskOp::Half { high }, Args::new(&[src]))),
            View::ToBits => (
                self.guest_int(),
                Op::Mask(MaskOp::ToBits, Args::new(&[src])),
            ),
            View::FromBits => (Ty::Mask, Op::Mask(MaskOp::FromBits, Args::new(&[src]))),
            View::Any => (Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[src]))),
            View::LaneBit => (Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[src]))),
        };
        let offset = self.sk.module.values[src.index()].offset;
        let v = self.sk.value(offset, ty, op);
        self.sk.derived.push((src, v));
        self.views.insert((src, view), v);
        if view == View::LaneBit {
            self.last_lane_bit = Some((src, v));
        }
        v
    }

    fn check(&self, s: Slot, window: Option<usize>) -> Result<Slot, V2Error> {
        let s = self.l.resolve(s);
        match self.l.node_window[s.node as usize] {
            Some(w) if window != Some(w) => Err(refused(
                Phase::Lift,
                self.at,
                "export patch window definition escapes",
            )),
            _ => Ok(s),
        }
    }

    fn node(&mut self, av: Av) -> Result<ValueId, V2Error> {
        if let Some(v) = self.vals[av as usize] {
            return Ok(v);
        }
        let aty = self.l.atys[av as usize];
        let v = match &self.l.nodes[av as usize] {
            Node::EntryExec => self.entry_exec,
            Node::Const(bits) => {
                let ty = self.ty(aty);
                self.konst(*bits, ty)
            }
            Node::Entry(reg) => {
                let (entry, reg) = (self.entry, *reg);
                let placed = {
                    let mut place = |ty: Ty, op: Op| self.entry_push(ty, op);
                    entry.value(reg, &mut place)
                };
                match placed {
                    Ok(Some(v)) => v,
                    Ok(None) => self.konst(0, Ty::U32),
                    Err(V2Error::Refused(r)) => {
                        return Err(V2Error::Refused(Refusal {
                            offset: r.offset.or(Some(self.at)),
                            ..r
                        }));
                    }
                    Err(e) => return Err(e),
                }
            }
            Node::Def { site, def } => {
                self.sk
                    .sites
                    .get(*site)
                    .and_then(|s| s.defs.get(*def))
                    .ok_or(Invalid::Definition(ValueId(av)))?
                    .value
            }
            Node::Phi { block } => {
                let ty = self.ty(aty);
                let v = self.sk.value(self.at, ty, Op::Phi(Vec::new()));
                self.sk.module.blocks[*block].instructions.push(v);
                self.phi_todo.push(av);
                v
            }
            Node::Masked { .. } | Node::Local { .. } => {
                return Err(Invalid::Definition(ValueId(av)).into());
            }
            Node::Poison(why) => return Err(refused(Phase::Lift, self.at, why)),
            Node::Pc(pc) => self.entry_push(Ty::U64, Op::Sys(SysValue::Pc(*pc))),
        };
        self.vals[av as usize] = Some(v);
        Ok(v)
    }

    /// A node's value as its register type, retyped at seal if its filler chose another.
    fn typed(&mut self, av: Av) -> Result<ValueId, V2Error> {
        let v = self.node(av)?;
        let ty = self.ty(self.l.atys[av as usize]);
        Ok(self.sk.demand(v, ty))
    }

    fn dword(&mut self, s: Slot) -> Result<ValueId, V2Error> {
        let v = self.typed(s.node)?;
        Ok(match self.l.atys[s.node as usize] {
            ATy::Mask if self.l.w64 => self.view(v, View::Half(s.dword == 1)),
            ATy::Mask => self.view(v, View::ToBits),
            ATy::Data(1) => v,
            ATy::Data(n) => {
                let lanes = self.sk.demand(v, dword_vec(n));
                self.view(lanes, View::Extract(s.dword))
            }
            ATy::Bool => return Err(refused(Phase::Lift, self.at, "SCC read as a register")),
        })
    }

    fn read_data(
        &mut self,
        slots: &[Slot],
        pre: &mut Vec<ValueId>,
        window: Option<usize>,
    ) -> Result<ValueId, V2Error> {
        if let [s] = *slots {
            let s = self.check(s, window)?;
            return self.dword(s);
        }
        let n = slots.len();
        let mut stack = [Slot { node: 0, dword: 0 }; 16];
        let mut heap = Vec::new();
        let resolved: &[Slot] = if n <= stack.len() {
            for (dst, &s) in stack[..n].iter_mut().zip(slots) {
                *dst = self.check(s, window)?;
            }
            &stack[..n]
        } else {
            heap.reserve(n);
            for &s in slots {
                heap.push(self.check(s, window)?);
            }
            &heap
        };
        self.read_data_checked(resolved, pre)
    }

    fn read_data_checked(
        &mut self,
        slots: &[Slot],
        pre: &mut Vec<ValueId>,
    ) -> Result<ValueId, V2Error> {
        let n = slots.len();
        if n == 1 {
            return self.dword(slots[0]);
        }
        let node = slots[0].node;
        let whole = slots
            .iter()
            .enumerate()
            .all(|(d, s)| s.node == node && s.dword == d as u8);
        if whole {
            match self.l.atys[node as usize] {
                ATy::Data(m) if usize::from(m) == n => return self.typed(node),
                ATy::Mask if n == usize::from(self.l.lanes_dw) => {
                    let v = self.typed(node)?;
                    return Ok(self.view(v, View::ToBits));
                }
                _ => {}
            }
        }
        let mut parts = Vec::with_capacity(n);
        for &s in slots {
            parts.push(self.dword(s)?);
        }
        let v = self.sk.value(self.at, dword_vec(n as u8), Op::Compose(parts));
        pre.push(v);
        Ok(self.sk.demand(v, data_ty(n as u8)))
    }

    fn read_mask(
        &mut self,
        slots: &[Slot],
        pre: &mut Vec<ValueId>,
        window: Option<usize>,
    ) -> Result<ValueId, V2Error> {
        let n = slots.len();
        let mut stack = [Slot { node: 0, dword: 0 }; 2];
        let mut heap = Vec::new();
        let s: &[Slot] = if n <= stack.len() {
            for (dst, &slot) in stack[..n].iter_mut().zip(slots) {
                *dst = self.check(slot, window)?;
            }
            &stack[..n]
        } else {
            heap.reserve(n);
            for &slot in slots {
                heap.push(self.check(slot, window)?);
            }
            &heap
        };
        let node = s[0].node;
        if self.l.atys[node as usize] == ATy::Mask
            && s.iter()
                .enumerate()
                .all(|(d, x)| x.node == node && x.dword == d as u8)
        {
            return self.typed(node);
        }
        let bits = self.read_data_checked(s, pre)?;
        Ok(self.view(bits, View::FromBits))
    }

    fn expr(
        &mut self,
        e: &Expr,
        pre: &mut Vec<ValueId>,
        window: Option<usize>,
    ) -> Result<ValueId, V2Error> {
        match e {
            Expr::Read(slots, Want::Data) => self.read_data(slots, pre, window),
            Expr::Read(slots, Want::Mask) => self.read_mask(slots, pre, window),
            Expr::Read(slots, Want::Bool) => {
                let s = self.check(slots[0], window)?;
                if self.l.atys[s.node as usize] != ATy::Bool {
                    return Err(refused(Phase::Lift, self.at, "SCC operand is not a bool"));
                }
                self.typed(s.node)
            }
            Expr::Const(bits, aty) => {
                let ty = self.ty(*aty);
                Ok(self.konst(*bits, ty))
            }
            Expr::FromBits(d) => {
                let d = self.expr(d, pre, window)?;
                Ok(self.view(d, View::FromBits))
            }
            Expr::Indexed(index, cands) => {
                let mut acc = self.konst(0, Ty::U32);
                for (k, &c) in cands.iter().enumerate().rev() {
                    let eq = self.index_is(*index, k as u16, pre, window)?;
                    let yes = self.read_data(&[c], pre, window)?;
                    acc = self.sk.value(
                        self.at,
                        Ty::U32,
                        Op::Select {
                            condition: eq,
                            yes,
                            no: acc,
                        },
                    );
                    pre.push(acc);
                }
                Ok(acc)
            }
        }
    }

    /// Whether the relative index read from M0 equals `k`.
    fn index_is(
        &mut self,
        index: Index,
        k: u16,
        pre: &mut Vec<ValueId>,
        window: Option<usize>,
    ) -> Result<ValueId, V2Error> {
        let m0 = self.read_data(&[index.m0], pre, window)?;
        let field = match index.part {
            IndexPart::Whole => m0,
            IndexPart::Src10 | IndexPart::Dst10 => {
                let shift = self.konst(if index.part == IndexPart::Dst10 { 16 } else { 0 }, Ty::U32);
                let ten = self.konst(10, Ty::U32);
                let key = (self.at, index.m0, index.part);
                match self.index_fields.get(&key) {
                    Some(&v) => v,
                    None => {
                        let v = self.sk.value(
                            self.at,
                            Ty::U32,
                            Op::Int(IntOp::Bfe { signed: false }, Args::new(&[m0, shift, ten])),
                        );
                        pre.push(v);
                        self.index_fields.insert(key, v);
                        v
                    }
                }
            }
        };
        let k = self.konst(u64::from(k), Ty::U32);
        let eq = self.sk.value(
            self.at,
            Ty::BOOL,
            Op::Int(
                IntOp::Cmp {
                    op: CmpOp::Eq,
                    signed: false,
                },
                Args::new(&[field, k]),
            ),
        );
        pre.push(eq);
        Ok(eq)
    }

    fn site(&mut self, k: usize, ps: &PSite, token: &mut [ValueId]) -> Result<(), V2Error> {
        let l = self.l;
        let b = ps.block;
        let exec_slot = self.check(ps.exec.unwrap_or(Slot { node: 0, dword: 0 }), ps.window)?;
        let exec = self.typed(exec_slot.node)?;
        let mut pre = Vec::new();
        let mut uses = Vec::with_capacity(ps.uses.len());
        for (op, e) in &ps.uses {
            uses.push(Use {
                operand: *op,
                value: self.expr(e, &mut pre, ps.window)?,
            });
        }
        let mode = ps.mode.unwrap_or(Lat::ENTRY);
        let id = self.sk.add_site_with(
            SiteSpec {
                block: BlockId(b),
                inst: ps.inst as u32,
                exec: ExecMask(exec),
                mode: mode.mode,
                uses,
                defs: &ps.defs,
                effects: &ps.effects,
                after: Some(EffectId(token[b])),
            },
            pre,
        )?;
        if id.0 as usize != k {
            return Err(Invalid::Region(BlockId(b)).into());
        }
        self.sk.sites[k].mode_unknown = mode.unknown;
        if let Some(last) = self.sk.sites[k].effects.last() {
            token[b] = last.value;
        }
        self.sk.sites[k].patch = ps.patch;
        self.sk.sites[k].materialized = true;
        if ps.locals.is_empty() && ps.fills.is_empty() {
            return Ok(());
        }
        let mut pre = std::mem::take(&mut self.pre_scratch);
        pre.clear();
        let mut full_launch = None;
        for &av in &ps.locals {
            let v = match &l.nodes[av as usize] {
                Node::Local { expr } => self.expr(expr, &mut pre, ps.window)?,
                Node::Masked { new, old } => {
                    let new = match new {
                        New::Def(d) => self.sk.sites[k].defs[*d].value,
                        New::Expr(e) => self.expr(e, &mut pre, ps.window)?,
                        New::Routed { def, index, k: at } => {
                            let def = self.sk.sites[k].defs[*def].value;
                            let def = self.sk.demand(def, Ty::U32);
                            let eq = self.index_is(*index, *at, &mut pre, ps.window)?;
                            let no = self.read_data(old, &mut pre, ps.window)?;
                            let sel = self.sk.value(
                                self.at,
                                Ty::U32,
                                Op::Select {
                                    condition: eq,
                                    yes: def,
                                    no,
                                },
                            );
                            pre.push(sel);
                            sel
                        }
                    };
                    if *full_launch
                        .get_or_insert_with(|| l.full_launch_with(exec_slot, &|i| &self.sk.code[i].1))
                    {
                        new
                    } else {
                        let ty = self.ty(l.atys[av as usize]);
                        let yes = self.sk.demand(new, ty);
                        let no = match self.read_data(old, &mut pre, ps.window) {
                            Err(V2Error::Refused(r)) => {
                                let at = r.offset.unwrap_or(self.at);
                                let v = self.sk.value(at, ty, Op::Refused(r.obligation));
                                pre.push(v);
                                v
                            }
                            no => no?,
                        };
                        let lane = self.view(exec, View::LaneBit);
                        let sel = self.sk.value(
                            self.at,
                            ty,
                            Op::Select {
                                condition: lane,
                                yes,
                                no,
                            },
                        );
                        pre.push(sel);
                        sel
                    }
                }
                _ => return Err(Invalid::Definition(ValueId(av)).into()),
            };
            self.vals[av as usize] = Some(v);
        }
        for (d, fill) in &ps.fills {
            let (ty, op) = match fill {
                AFill::Mask(op, args) => {
                    let mut vs = [ValueId(0); 4];
                    if args.len() <= vs.len() {
                        for (slot, a) in vs.iter_mut().zip(args) {
                            *slot = self.expr(a, &mut pre, ps.window)?;
                        }
                        (Ty::Mask, Op::Mask(*op, Args::new(&vs[..args.len()])))
                    } else {
                        let mut heap = Vec::with_capacity(args.len());
                        for a in args {
                            heap.push(self.expr(a, &mut pre, ps.window)?);
                        }
                        (Ty::Mask, Op::Mask(*op, Args::new(&heap)))
                    }
                }
                AFill::Any(src) => {
                    let v = self.sk.sites[k].defs[*src].value;
                    (Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[v])))
                }
                AFill::AnyOr { mask, upper, hi } => {
                    let v = self.sk.sites[k].defs[*mask].value;
                    let any = self.sk.value(self.at, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[v])));
                    pre.push(any);
                    let yes = self.konst(1, Ty::BOOL);
                    let no = match upper {
                        Upper::Zero | Upper::Ones => self.konst(u64::from(*upper == Upper::Ones), Ty::BOOL),
                        Upper::Src | Upper::NotSrc => {
                            let h = self.expr(hi, &mut pre, ps.window)?;
                            let k = self.konst(if *upper == Upper::NotSrc { u64::from(u32::MAX) } else { 0 }, Ty::U32);
                            let ne = Op::Int(IntOp::Cmp { op: CmpOp::Lg, signed: false }, Args::new(&[h, k]));
                            let ne = self.sk.value(self.at, Ty::BOOL, ne);
                            pre.push(ne);
                            ne
                        }
                    };
                    (Ty::BOOL, Op::Select { condition: any, yes, no })
                }
                AFill::CmpxExec(cmp) => {
                    let c = self.sk.sites[k].defs[*cmp].value;
                    (Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[exec, c])))
                }
            };
            let def = self.sk.sites[k].defs[*d];
            if def.owner != Owner::A {
                return Err(Invalid::Owner(def.slot).into());
            }
            let v = &mut self.sk.module.values[def.value.index()];
            v.ty = ty;
            v.op = op;
        }
        if !pre.is_empty() {
            self.sk.sites[k].prelude.extend_from_slice(&pre);
        }
        self.pre_scratch = pre;
        Ok(())
    }

    fn terminators(&mut self, token: &[ValueId], eff_phi: &[ValueId]) -> Result<(), V2Error> {
        let l = self.l;
        let none = Slot { node: 0, dword: 0 };
        for (b, lb) in l.layout.blocks.iter().enumerate() {
            if let Some(i) = l.insts[b].clone().last() {
                self.at = l.code[i].offset;
            }
            let pb = &l.blocks[b];
            let ein = self.check(pb.exec_in.unwrap_or(none), None)?;
            let eout = self.check(pb.exec_out.unwrap_or(none), None)?;
            let exec_in = self.typed(ein.node)?;
            let exec = ExecMask(self.typed(eout.node)?);
            let edge = |to: usize| Edge {
                to: BlockId(to),
                exec,
            };
            let term = match lb.term {
                Term::Jump(t) => Terminator::Jump(edge(t)),
                Term::Break(t) => Terminator::Break(edge(t)),
                Term::Continue(t) => Terminator::Continue(edge(t)),
                Term::Return => Terminator::Return,
                Term::If { yes, no } => {
                    let Some((c, Some(s))) = pb.cond else {
                        return Err(refused(Phase::Structure, self.at, "branch condition"));
                    };
                    let s = self.check(s, None)?;
                    let condition = match c {
                        Branch::Guest(Cond::Scc) | Branch::Flag(_) => {
                            if l.atys[s.node as usize] != ATy::Bool {
                                return Err(refused(Phase::Lift, self.at, "SCC branch condition"));
                            }
                            self.typed(s.node)?
                        }
                        Branch::Guest(Cond::Vcc | Cond::Exec) => {
                            let m = self.typed(s.node)?;
                            self.view(m, View::Any)
                        }
                    };
                    Terminator::If {
                        condition,
                        yes: edge(yes),
                        no: edge(no),
                    }
                }
            };
            let blk = &mut self.sk.module.blocks[b];
            blk.exec = ExecMask(exec_in);
            blk.terminator = term;
        }
        for (b, &phi) in eff_phi.iter().enumerate().skip(1) {
            let arms = l.preds[b].iter().map(|e| (*e, token[e.from.0])).collect();
            self.sk.module.values[phi.index()].op = Op::Phi(arms);
        }
        Ok(())
    }

    fn phi_arms(&mut self, p: Av) -> Result<(), V2Error> {
        let l = self.l;
        let Node::Phi { block } = l.nodes[p as usize] else {
            return Err(Invalid::Phi(ValueId(p)).into());
        };
        let phi = self.vals[p as usize].ok_or(Invalid::Phi(ValueId(p)))?;
        let arms = &l.phis[&p];
        let mut out = Vec::with_capacity(arms.len());
        for (e, &s) in l.preds[block].iter().zip(arms) {
            let s = self.check(s, None)?;
            let v = match l.atys[p as usize] {
                ATy::Data(_) => match self.dword(s) {
                    Err(V2Error::Refused(r)) => {
                        let ty = self.sk.module.values[phi.index()].ty;
                        let v = self.sk.value(r.offset.unwrap_or(self.at), ty, Op::Refused(r.obligation));
                        self.sk.module.blocks[0].instructions.push(v);
                        v
                    }
                    v => v?,
                },
                ATy::Mask | ATy::Bool => self.typed(s.node)?,
            };
            out.push((*e, v));
        }
        self.sk.module.values[phi.index()].op = Op::Phi(out);
        Ok(())
    }
}

