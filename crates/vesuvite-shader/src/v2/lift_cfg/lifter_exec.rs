use super::super::contracts::{Phase, V2Error};
use super::super::ir::CodeConsts;
use super::super::lift_io;
use super::admit::{
    DefClass, DefSpec, Operand, Owner, Plan, Reg, Want, d_mode_read, exec_dwords, mask_const,
    plan_into,
};
use super::lifter_scan::Lifter;
use super::masks::{self, Cond, MaskSop, ModeLat as Lat};
use super::refused;
use super::regions::Kind;
use super::ssa_types::{
    AFill, ATy, Av, Branch, Expr, Index, IndexPart, New, Node, PSite, Relative, Slot, Special, Var,
};
use crate::{HwStage, gfx10};
use std::rc::Rc;

impl<'a> Lifter<'a> {
    pub(super) fn block(&mut self, b: usize) -> Result<(), V2Error> {
        let exec = self.read(b, Var::Exec);
        self.blocks[b].exec_in = Some(exec);
        if let Kind::Set(k) = self.layout.blocks[b].kind {
            for idx in 0..self.layout.sets[k].len() {
                let (f, v) = self.layout.sets[k][idx];
                let node = self.konst(u64::from(v), ATy::Bool);
                self.set(b, Var::Flag(f), Slot { node, dword: 0 });
            }
        }
        let mut mode = self.modes[b];
        let has_windows = !self.windows.is_empty();
        for i in self.insts[b].clone() {
            if has_windows
                && let Some(w) = self.window_of[i]
                && self.windows[w].range.start == i
            {
                self.capture(b, w);
            }
            self.instruction(b, i, mode)?;
            if self.has_mode_inst {
                mode = self.mode_step(i, mode)?;
            }
        }
        let exec = self.read(b, Var::Exec);
        self.blocks[b].exec_out = Some(exec);
        if let Some((c, _)) = self.blocks[b].cond {
            let var = match c {
                Branch::Guest(Cond::Scc) => Var::Scc,
                Branch::Guest(Cond::Vcc) => Var::Vcc,
                Branch::Guest(Cond::Exec) => Var::Exec,
                Branch::Flag(f) => Var::Flag(f),
            };
            let s = self.read(b, var);
            self.blocks[b].cond = Some((c, Some(s)));
        }
        Ok(())
    }

    /// §2.8.7 P1-3: the patch reads its source VGPRs as they enter the window.
    fn capture(&mut self, b: usize, w: usize) {
        let site = self.windows[w].site;
        let mut srcs = Vec::new();
        for (k, r) in site.srcs.iter().enumerate() {
            if let Some(r) = r {
                let slot = self.read(b, Var::V(u16::from(*r)));
                srcs.push((
                    Operand::PatchSrc(k as u8),
                    Expr::Read(vec![slot], Want::Data),
                ));
            }
        }
        self.windows[w].srcs = srcs;
    }

    fn exports_kill(&self, done: bool, vm: bool) -> bool {
        self.native.stage == HwStage::Ps && done && vm
    }

    fn instruction(&mut self, b: usize, i: usize, mode: Lat) -> Result<(), V2Error> {
        let code = self.code;
        let inst = &code[i];
        let name = inst.name().unwrap_or("");
        let window = self.window_of[i];
        let at = |why| refused(Phase::Lift, inst.offset, why);
        match self.special[i] {
            Special::FarJump => return Ok(()),
            Special::Fetch => return self.fetch_site(b, i),
            Special::PatchedExp(w) => return self.patch_site(b, i, w),
            Special::None => {}
        }
        match name {
            "s_setreg_imm32_b32" | "s_setreg_b32" | "s_round_mode" | "s_denorm_mode" => {
                return if window.is_some() {
                    Err(at("export patch window shape"))
                } else {
                    Ok(())
                };
            }
            "s_getpc_b64" => return self.getpc(b, i).map_err(at),
            "s_setpc_b64" => return Err(at("s_setpc_b64 without a far-jump target")),
            "s_swappc_b64" => return Err(at("s_swappc_b64 outside the fetch prologue")),
            _ => {}
        }
        let (rel, shifted) = self.relative(b, i)?;
        let all = Rc::clone(&self.fields);
        let fields = shifted.as_ref().unwrap_or(&all[i]);
        let mask_dst = self.mask_class(b, inst, fields);
        let mut plan = std::mem::take(&mut self.plan_scratch);
        let res = self.instruction_planned(b, i, mode, &mut plan, fields, mask_dst, rel);
        self.plan_scratch = plan;
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn instruction_planned(
        &mut self,
        b: usize,
        i: usize,
        mode: Lat,
        plan: &mut Plan,
        fields: &gfx10::Fields,
        mask_dst: bool,
        rel: Relative,
    ) -> Result<(), V2Error> {
        let code = self.code;
        let inst = &code[i];
        let name = inst.name().unwrap_or("");
        let window = self.window_of[i];
        let off = inst.offset;
        let at = |why| refused(Phase::Lift, off, why);
        plan_into(plan, inst, fields, mask_dst);
        match plan.adm.site {
            Owner::Nop => return Ok(()),
            Owner::Refuse(why) => return Err(at(why)),
            _ => {}
        }
        if window.is_some()
            && (plan.adm.site != Owner::B
                || !plan.adm.effects.is_empty()
                || plan.adm.defs.iter().any(|d| d.owner != Owner::B))
        {
            return Err(at("export patch window shape"));
        }
        let fp = matches!(
            inst.encoding,
            gfx10::Encoding::Vop1
                | gfx10::Encoding::Vop2
                | gfx10::Encoding::Vopc
                | gfx10::Encoding::Vop3
                | gfx10::Encoding::Vop3p
                | gfx10::Encoding::Vintrp
        );
        if mode.unknown & d_mode_read(name, fp, plan.adm.site) != 0 {
            return Err(at("dynamic MODE"));
        }
        if let gfx10::Fields::Exp { done, vm, .. } = *fields
            && self.exports_kill(done, vm)
        {
            plan.adm.effects.push(Owner::D);
        }
        if rel.dst.is_some() {
            for t in plan.targets.iter_mut().zip(&plan.adm.defs) {
                if t.1.operand == Operand::Dst(0) {
                    *t.0 = Reg::None;
                }
            }
        }
        self.emit(b, i, mode, plan, fields, rel)
    }

    /// `v_movrel*` with a constant M0 is a plain register access, returned as shifted fields; a dynamic M0 selects
    /// among candidates.
    fn relative(&mut self, b: usize, i: usize) -> Result<(Relative, Option<gfx10::Fields>), V2Error> {
        let name = self.code[i].name().unwrap_or("");
        let (src, dst) = match name {
            "v_movrels_b32" => (Some(IndexPart::Whole), None),
            "v_movreld_b32" => (None, Some(IndexPart::Whole)),
            "v_movrelsd_b32" | "v_swaprel_b32" => (Some(IndexPart::Whole), Some(IndexPart::Whole)),
            "v_movrelsd_2_b32" => (Some(IndexPart::Src10), Some(IndexPart::Dst10)),
            _ => return Ok((Relative::default(), None)),
        };
        let m0 = self.read(b, Var::S(124));
        let r = self.resolve(m0);
        let constant = match (&self.nodes[r.node as usize], self.known.get(&r.node)) {
            (Node::Const(c), _) if r.dword == 0 => Some(*c as u32),
            (_, Some(&c)) if r.dword == 0 => Some(c),
            _ => None,
        };
        let limit = u32::from(self.native.vgprs).min(256);
        let gfx10::Fields::Valu(v) = &self.fields[i] else {
            return Err(self.at(i, "v_movrel form"));
        };
        let Some(c) = constant else {
            if name == "v_swaprel_b32" {
                return Err(self.at(i, "dynamic v_swaprel index"));
            }
            let base = |op: Option<&gfx10::Operand>| match op {
                Some(gfx10::Operand::Vector { reg, .. }) => Some(u16::from(*reg)),
                _ => None,
            };
            let mut rel = Relative::default();
            let span = |reg: u16| (limit as u16).saturating_sub(reg);
            if let Some(part) = src {
                let reg = base(v.src.first()).ok_or_else(|| self.at(i, "v_movrel form"))?;
                rel.src = Some((Index { m0, part }, reg, span(reg)));
            }
            if let Some(part) = dst {
                let reg = base(v.dst.as_ref()).ok_or_else(|| self.at(i, "v_movrel form"))?;
                rel.dst = Some((Index { m0, part }, reg, span(reg)));
            }
            return Ok((rel, None));
        };
        let mut v = v.clone();
        let shift = |op: &mut gfx10::Operand, index: u32| -> bool {
            match op {
                gfx10::Operand::Vector { reg, .. } => {
                    let r = u32::from(*reg).saturating_add(index);
                    if r >= limit {
                        return false;
                    }
                    *reg = r as u8;
                    true
                }
                _ => false,
            }
        };
        if let Some(part) = src
            && !v.src.first_mut().is_some_and(|op| shift(op, part.of(c)))
        {
            return Err(self.at(i, "v_movrel index outside the program's VGPRs"));
        }
        if let Some(part) = dst
            && !v.dst.as_mut().is_some_and(|op| shift(op, part.of(c)))
        {
            return Err(self.at(i, "v_movrel index outside the program's VGPRs"));
        }
        Ok((Relative::default(), Some(gfx10::Fields::Valu(v))))
    }

    /// Mask lattice: a width-matched SALU bitwise op is mask-class when it writes EXEC/VCC or reads only masks.
    fn mask_class(&mut self, b: usize, inst: &gfx10::Instruction, fields: &gfx10::Fields) -> bool {
        let gfx10::Fields::Sop { dst, src, .. } = fields else {
            return false;
        };
        let name = inst.name().unwrap_or("");
        if !matches!(
            masks::mask_sop(name, self.w64),
            Some(MaskSop::Binary(_) | MaskSop::Unary(_) | MaskSop::Mov | MaskSop::Cselect)
        ) {
            return false;
        }
        if let Some(gfx10::Operand::Scalar {
            code: 106 | 126, ..
        }) = dst
        {
            return true;
        }
        let mut regs = 0;
        let mut slots_buf = std::mem::take(&mut self.slot_scratch);
        let mut ok = true;
        for f in src {
            if let gfx10::Operand::Scalar { code, .. } = f
                && *code != gfx10::NULL
            {
                regs += 1;
                if self.read_reg_into(b, *f, &mut slots_buf).is_err()
                    || slots_buf.len() != usize::from(self.lanes_dw)
                {
                    ok = false;
                    break;
                }
                let first = self.resolve(slots_buf[0]);
                let whole = self.atys[first.node as usize] == ATy::Mask
                    && first.dword == 0
                    && slots_buf.iter().enumerate().skip(1).all(|(d, &x)| {
                        let x = self.resolve(x);
                        x.node == first.node && x.dword == d as u8
                    });
                if !whole {
                    ok = false;
                    break;
                }
            }
        }
        self.slot_scratch = slots_buf;
        ok && regs > 0
    }

    fn site(&mut self, b: usize, i: usize, mode: Lat, exec: Slot) -> usize {
        self.sites.push(PSite {
            block: b,
            inst: i,
            exec: Some(exec),
            mode: Some(mode),
            window: self.window_of[i],
            ..PSite::default()
        });
        self.sites.len() - 1
    }

    /// EXEC covers every invocation, so a lane-masked VGPR write leaves no old lane.
    fn full_launch(&self, exec: Slot) -> bool {
        self.full_launch_with(exec, &|i| &self.fields[i])
    }

    pub(super) fn full_launch_with<'f>(
        &self,
        exec: Slot,
        field: &dyn Fn(usize) -> &'f gfx10::Fields,
    ) -> bool {
        self.launches_all_with(self.resolve(exec).node, field)
    }

    /// The entry EXEC (in PS it leaves out only helpers, whose VGPRs Vulkan computes for derivatives), `s_wqm` of it, the all-ones constant, or an `s_mov` copy of one of these.
    fn launches_all_with<'f>(
        &self,
        node: Av,
        field: &dyn Fn(usize) -> &'f gfx10::Fields,
    ) -> bool {
        if node == self.entry_exec {
            return true;
        }
        let Node::Def { site, def: 0 } = self.nodes[node as usize] else {
            return false;
        };
        if self.atys[node as usize] != ATy::Mask {
            return false;
        }
        let ps = &self.sites[site];
        match self.code[ps.inst].name() {
            Some("s_wqm_b32" | "s_wqm_b64") => {
                self.native.stage == HwStage::Ps && self.whole_mask(ps) == Some(self.entry_exec)
            }
            Some("s_mov_b32" | "s_mov_b64") => {
                let all = if self.w64 { u64::MAX } else { u64::from(u32::MAX) };
                let width = if self.w64 { "s_mov_b64" } else { "s_mov_b32" };
                match field(ps.inst) {
                    gfx10::Fields::Sop { src, .. } if self.code[ps.inst].name() == Some(width) => {
                        src.first().and_then(|&f| mask_const(f, self.w64)) == Some(all)
                            || self.whole_mask(ps).is_some_and(|n| self.launches_all_with(n, field))
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// The one mask node a site reads whole as its only source.
    fn whole_mask(&self, ps: &PSite) -> Option<Av> {
        let [(Operand::Src(0), Expr::Read(slots, Want::Mask))] = ps.uses.as_slice() else {
            return None;
        };
        let node = self.resolve(*slots.first()?).node;
        let whole = slots.len() == usize::from(self.lanes_dw)
            && slots.iter().enumerate().all(|(d, &s)| {
                let s = self.resolve(s);
                s.node == node && usize::from(s.dword) == d
            });
        whole.then_some(node)
    }

    /// Definition nodes, lane-masked old-value selects, then register writes, in that order.
    pub(super) fn write_defs(
        &mut self,
        b: usize,
        site: usize,
        targets: &[Reg],
        exec: Slot,
    ) -> Result<Option<Av>, &'static str> {
        let window = self.sites[site].window;
        let n_defs = self.sites[site].defs.len();
        let mut stack_vals: [Av; 4] = [0; 4];
        let mut heap_vals = if n_defs > stack_vals.len() {
            Vec::with_capacity(n_defs)
        } else {
            Vec::new()
        };
        let mut first_node = None;
        let mut full = None;
        for k in 0..n_defs {
            let d = self.sites[site].defs[k];
            let aty = match d.class {
                DefClass::Mask => ATy::Mask,
                DefClass::Scc => ATy::Bool,
                _ => ATy::Data(d.dwords),
            };
            let n = self.node(Node::Def { site, def: k }, aty, window);
            if k == 0 {
                first_node = Some(n);
            }
            let mut v = n;
            if d.lane_masked
                && !*full.get_or_insert_with(|| self.full_launch(exec))
                && let Reg::Op(op) = targets[k]
            {
                let old = self.read_reg(b, op)?;
                v = self.node(
                    Node::Masked {
                        new: New::Def(k),
                        old,
                    },
                    aty,
                    window,
                );
                self.sites[site].locals.push(v);
            }
            if n_defs <= stack_vals.len() {
                stack_vals[k] = v;
            } else {
                heap_vals.push(v);
            }
        }
        let values: &[Av] = if n_defs <= stack_vals.len() {
            &stack_vals[..n_defs]
        } else {
            &heap_vals
        };
        for (k, &v) in values.iter().enumerate() {
            let var = match targets[k] {
                Reg::Op(op) => {
                    self.write_reg(b, site, op, v)?;
                    continue;
                }
                Reg::Scc => Var::Scc,
                Reg::Exec => Var::Exec,
                Reg::Vcc => Var::Vcc,
                Reg::M0 => Var::S(124),
                Reg::None => continue,
            };
            self.set(b, var, Slot { node: v, dword: 0 });
        }
        Ok(first_node)
    }

    fn emit(
        &mut self,
        b: usize,
        i: usize,
        mode: Lat,
        plan: &mut Plan,
        fields: &gfx10::Fields,
        rel: Relative,
    ) -> Result<(), V2Error> {
        let off = self.code[i].offset;
        let at = |why| refused(Phase::Lift, off, why);
        let name = self.code[i].name().unwrap_or("");
        let exec = self.read(b, Var::Exec);
        let site = self.site(b, i, mode, exec);
        let cross = plan.exec.is_some() && exec_dwords(name) != self.lanes_dw;
        let mut uses = Vec::with_capacity(plan.uses.len());
        for &(op, reg, want) in &plan.uses {
            // A cross-width EXEC op's source is a register pair or single, not a guest-width mask.
            let want = if cross && matches!(op, Operand::Src(_)) { Want::Data } else { want };
            let e = match rel.src {
                Some((index, base, n)) if op == Operand::Src(0) => {
                    let cands = (base..base + n).map(|r| self.read(b, Var::V(r))).collect();
                    Expr::Indexed(index, cands)
                }
                _ => self.use_expr(b, reg, want).map_err(at)?,
            };
            uses.push((op, e));
        }
        self.sites[site].uses = uses;
        if name == "v_swap_b32" {
            return self.swap(b, site, fields).map_err(at);
        }
        self.sites[site].defs = plan.adm.defs.clone();
        self.sites[site].effects = plan.adm.effects.clone();
        if let Some(MaskSop::Exec {
            op,
            exec_first,
            wrexec,
        }) = plan.exec
        {
            let gfx10::Fields::Sop { dst, src, .. } = fields else {
                return Err(at("exec op form"));
            };
            if cross {
                return self
                    .cross_exec(
                        b,
                        site,
                        exec,
                        (op, exec_first, wrexec),
                        (*dst, src[0]),
                        &mut plan.targets,
                    )
                    .map_err(at);
            }
            let s = self.mask_operand(b, src[0]).map_err(at)?;
            let old = Expr::Read(self.mask_slots(b, Var::Exec), Want::Mask);
            let args = if exec_first {
                vec![old, s]
            } else {
                vec![s, old]
            };
            self.sites[site].fills = vec![(0, AFill::Mask(op, args)), (1, AFill::Any(0))];
            let old_exec = self.read(b, Var::Exec).node;
            let first = self.write_defs(b, site, &plan.targets, exec).map_err(at)?;
            if let Some(d) = dst.filter(|d| {
                !matches!(
                    d,
                    gfx10::Operand::Scalar {
                        code: gfx10::NULL,
                        ..
                    }
                )
            }) {
                let keep = if wrexec {
                    first.ok_or_else(|| at("exec op form"))?
                } else {
                    old_exec
                };
                self.write_reg(b, site, d, keep).map_err(at)?;
            }
            return Ok(());
        }
        if name.starts_with("v_cmpx") {
            self.sites[site].fills = vec![(1, AFill::CmpxExec(0))];
        }
        let first = self.write_defs(b, site, &plan.targets, exec).map_err(at)?;
        if let Some((index, base, n)) = rel.dst {
            let def = (plan.adm.defs.iter())
                .position(|d| d.operand == Operand::Dst(0))
                .ok_or_else(|| at("v_movrel form"))?;
            let window = self.sites[site].window;
            for k in 0..n {
                let old = self.read(b, Var::V(base + k));
                let new = New::Routed { def, index, k };
                let node = self.node(Node::Masked { new, old: vec![old] }, ATy::Data(1), window);
                self.sites[site].locals.push(node);
                self.set(b, Var::V(base + k), Slot { node, dword: 0 });
            }
        }
        if let (Some(n), "s_mov_b32" | "s_movk_i32", gfx10::Fields::Sop { src, imm, .. }) =
            (first, name, fields)
        {
            let c = match (name, src.first(), imm) {
                ("s_movk_i32", _, Some(k)) => Some(*k as i16 as i32 as u32),
                (_, Some(gfx10::Operand::Literal(x)), _) => Some(*x),
                (_, Some(gfx10::Operand::Const(c @ 128..=192)), _) => Some(u32::from(*c - 128)),
                (_, Some(gfx10::Operand::Const(c @ 193..=208)), _) => {
                    Some((-(i32::from(*c) - 192)) as u32)
                }
                _ => None,
            };
            if let Some(c) = c {
                self.known.insert(n, c);
            }
        }
        Ok(())
    }

    /// `v_swap_b32`: two lane-masked copies A makes by register renaming or old-value selects.
    fn swap(&mut self, b: usize, site: usize, fields: &gfx10::Fields) -> Result<(), &'static str> {
        let gfx10::Fields::Valu(v) = fields else {
            return Err("v_swap form");
        };
        let (Some(dst @ gfx10::Operand::Vector { .. }), Some(src @ gfx10::Operand::Vector { .. })) =
            (v.dst, v.src.first().copied())
        else {
            return Err("v_swap form");
        };
        if v.dpp.is_some() || v.sdwa.is_some() {
            return Err("v_swap with DPP or SDWA");
        }
        let exec = self.sites[site].exec.ok_or("v_swap form")?;
        let a = self.read_reg(b, src)?;
        let d = self.read_reg(b, dst)?;
        let window = self.sites[site].window;
        let full = self.full_launch(exec);
        for (to, from, old) in [(dst, a.clone(), d.clone()), (src, d, a)] {
            if full {
                if let gfx10::Operand::Vector { reg, .. } = to {
                    self.set(b, Var::V(u16::from(reg)), from[0]);
                }
                continue;
            }
            let n = self.node(
                Node::Masked {
                    new: New::Expr(Expr::Read(from, Want::Data)),
                    old,
                },
                ATy::Data(1),
                window,
            );
            self.sites[site].locals.push(n);
            self.write_reg(b, site, to, n)?;
        }
        Ok(())
    }

    /// The VS fetch call: D fills one effect per `fetch_rows` row and `Dst(n)` per fetched VGPR.
    fn fetch_site(&mut self, b: usize, i: usize) -> Result<(), V2Error> {
        let rows = lift_io::fetch_rows(self.native)?;
        let exec = self.read(b, Var::Exec);
        let site = self.site(b, i, Lat::ENTRY, exec);
        let mut targets = Vec::new();
        let mut n = 0u8;
        for row in &rows {
            for &v in &row.vgprs {
                self.sites[site].defs.push(DefSpec {
                    operand: Operand::Dst(n),
                    owner: Owner::D,
                    dwords: 1,
                    class: DefClass::Data,
                    lane_masked: true,
                });
                targets.push(Reg::Op(gfx10::Operand::Vector { reg: v, dwords: 1 }));
                n += 1;
            }
        }
        self.sites[site].effects = vec![Owner::D; rows.len()];
        self.write_defs(b, site, &targets, exec)
            .map_err(|why| self.at(i, why))?;
        let ret = match &self.fields[i] {
            gfx10::Fields::Sop { dst, .. } => *dst,
            _ => None,
        };
        self.poison(b, ret, false, "read of the fetch return address");
        Ok(())
    }

    /// The patch site at the original compressed `exp`: window-entry sources and D's export effect(s).
    fn patch_site(&mut self, b: usize, i: usize, w: usize) -> Result<(), V2Error> {
        let exec = self.read(b, Var::Exec);
        let site = self.site(b, i, Lat::ENTRY, exec);
        let p = self.windows[w].site;
        self.sites[site].uses = self.windows[w].srcs.clone();
        self.sites[site].effects = vec![Owner::D];
        if self.exports_kill(p.done, p.vm) {
            self.sites[site].effects.push(Owner::D);
        }
        self.sites[site].patch = Some(p);
        Ok(())
    }
}

/// The bytes past the last decoded instruction, as the table PC-relative loads read; only when a PC is taken.
pub(super) fn code_consts(l: &Lifter<'_>) -> Option<CodeConsts> {
    if !l.nodes.iter().any(|n| matches!(n, Node::Pc(_))) {
        return None;
    }
    let base = l.code.iter().map(|i| i.offset + 4 * i.words.len()).max()?;
    let words: Box<[u32]> = l
        .native
        .code
        .get(base..)?
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    (!words.is_empty()).then_some(CodeConsts {
        base: base as u32,
        words,
    })
}
