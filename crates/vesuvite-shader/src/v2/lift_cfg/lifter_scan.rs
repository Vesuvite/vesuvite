use super::super::cfg::{BlockId, EdgeId};
use super::super::contracts::{Phase, V2Error, refuse};
use super::super::ir::{FxMap, Invalid};
use super::admit::{Owner, Plan, owner_of};
use super::masks::{self, Cond, ModeLat as Lat};
use super::refused;
use super::regions::{self, GuestBlock, GuestTerm, Kind, Layout, Term};
use super::ssa_types::{
    ATy, Av, Branch, Cur, EntryNodes, Node, PBlock, PSite, Slot, Special, Ssa, Survey, VarSpace,
    Window,
};
use crate::{HwStage, NativeProgram, StageIo, gfx10};
use std::rc::Rc;

/// Phase one: guest CFG, regions and register SSA over abstract values.
pub(super) struct Lifter<'a> {
    pub(super) native: &'a NativeProgram,
    pub(super) code: &'a [gfx10::Instruction],
    /// Shared so an instruction's fields stay borrowed across `&mut self` lifting; moved into the skeleton after.
    pub(super) fields: Rc<Vec<gfx10::Fields>>,
    pub(super) w64: bool,
    pub(super) lanes_dw: u8,
    pub(super) layout: Layout,
    pub(super) preds: Vec<Vec<EdgeId>>,
    pub(super) insts: Vec<std::ops::Range<usize>>,
    pub(super) special: Vec<Special>,
    pub(super) windows: Vec<Window>,
    pub(super) window_of: Vec<Option<usize>>,
    pub(super) modes: Vec<Lat>,
    pub(super) has_mode_inst: bool,
    pub(super) nodes: Vec<Node>,
    pub(super) atys: Vec<ATy>,
    pub(super) node_window: Vec<Option<usize>>,
    pub(super) cur: Cur,
    pub(super) ssa: Ssa,
    pub(super) phis: FxMap<Av, Vec<Slot>>,
    pub(super) entry_nodes: EntryNodes,
    pub(super) consts: FxMap<(u64, ATy), Av>,
    /// Each node's trivial-phi replacement, dense by node.
    pub(super) alias: Vec<Option<Slot>>,
    pub(super) known: FxMap<Av, u32>,
    pub(super) sites: Vec<PSite>,
    pub(super) blocks: Vec<PBlock>,
    pub(super) entry_exec: Av,
    pub(super) plan_scratch: Plan,
    pub(super) slot_scratch: Vec<Slot>,
    pub(super) walked_scratch: Vec<usize>,
}

impl<'a> Lifter<'a> {
    pub(super) fn new(native: &'a NativeProgram, code: &'a [gfx10::Instruction]) -> Result<Self, V2Error> {
        let mut l = Self::blank(native, code)?;
        l.guest()?;
        l.modes()?;
        l.run()?;
        let Ssa::Survey(seen) = std::mem::replace(&mut l.ssa, Ssa::Survey(Survey::default())) else {
            return Err(Invalid::Region(BlockId(0)).into());
        };
        l.unsurvey();
        l.place(seen);
        l.run()?;
        l.fill_phis();
        if let Ssa::Placed(p) = &l.ssa
            && let Some(b) = p.miss
        {
            return Err(Invalid::Region(BlockId(b)).into());
        }
        l.trivial();
        Ok(l)
    }

    /// Drop everything the survey pass built, back to the state `modes` left; layout, code and MODE are untouched.
    fn unsurvey(&mut self) {
        self.nodes.clear();
        self.atys.clear();
        self.node_window.clear();
        self.cur = Cur::default();
        self.phis.clear();
        self.entry_nodes.clear();
        self.consts.clear();
        self.alias.clear();
        self.known.clear();
        self.sites.clear();
        for b in &mut self.blocks {
            b.exec_in = None;
            b.exec_out = None;
            if let Some((_, s)) = &mut b.cond {
                *s = None;
            }
        }
        for w in &mut self.windows {
            w.srcs.clear();
        }
        self.entry_exec = self.node(Node::EntryExec, ATy::Mask, None);
    }

    fn run(&mut self) -> Result<(), V2Error> {
        let n = self.layout.blocks.len();
        let space = VarSpace::of(&self.layout);
        let survey = matches!(self.ssa, Ssa::Survey(_));
        self.cur = Cur::new(space, n, !survey);
        if survey {
            self.ssa = Ssa::Survey(Survey::new(space, n));
        }
        for b in 0..n {
            self.cur.enter(b);
            self.block(b)?;
            self.cur.leave();
            if let Ssa::Placed(p) = &mut self.ssa {
                p.done[b] = true;
            }
        }
        Ok(())
    }

    pub(super) fn blank(native: &'a NativeProgram, code: &'a [gfx10::Instruction]) -> Result<Self, V2Error> {
        if matches!(
            native.stage,
            HwStage::Ls | HwStage::Hs | HwStage::Es | HwStage::Gs
        ) {
            return Err(refuse(Phase::Lift, "stage not supported"));
        }
        if code.is_empty() {
            return Err(refuse(Phase::Structure, "empty program"));
        }
        let w64 = native.wave64;
        let node_cap = code.len().saturating_mul(2);
        let mut l = Lifter {
            native,
            code,
            fields: Rc::new(code.iter().map(|i| i.fields(w64)).collect()),
            w64,
            lanes_dw: if w64 { 2 } else { 1 },
            layout: Layout {
                blocks: Vec::new(),
                regions: Vec::new(),
                sets: Vec::new(),
            },
            preds: Vec::new(),
            insts: Vec::new(),
            special: vec![Special::None; code.len()],
            windows: Vec::new(),
            window_of: vec![None; code.len()],
            modes: Vec::new(),
            has_mode_inst: false,
            nodes: Vec::with_capacity(node_cap),
            atys: Vec::with_capacity(node_cap),
            node_window: Vec::with_capacity(node_cap),
            cur: Cur::default(),
            ssa: Ssa::Survey(Survey::default()),
            phis: FxMap::default(),
            entry_nodes: EntryNodes::new(),
            consts: FxMap::default(),
            alias: Vec::new(),
            known: FxMap::default(),
            sites: Vec::with_capacity(code.len()),
            blocks: Vec::new(),
            entry_exec: 0,
            plan_scratch: Plan::default(),
            slot_scratch: Vec::new(),
            walked_scratch: Vec::new(),
        };
        l.entry_exec = l.node(Node::EntryExec, ATy::Mask, None);
        Ok(l)
    }

    pub(super) fn at(&self, i: usize, why: &'static str) -> V2Error {
        refused(Phase::Lift, self.code[i].offset, why)
    }

    pub(super) fn node(&mut self, node: Node, aty: ATy, window: Option<usize>) -> Av {
        self.nodes.push(node);
        self.atys.push(aty);
        self.node_window.push(window);
        (self.nodes.len() - 1) as Av
    }

    pub(super) fn konst(&mut self, bits: u64, aty: ATy) -> Av {
        if let Some(&n) = self.consts.get(&(bits, aty)) {
            return n;
        }
        let n = self.node(Node::Const(bits), aty, None);
        self.consts.insert((bits, aty), n);
        n
    }

    /// Guest blocks, then regions.
    fn guest(&mut self) -> Result<(), V2Error> {
        let code = self.code;
        let (guest, ranges, conds) = self.guest_blocks()?;
        let layout = regions::structure(&guest).map_err(|r| {
            let last = ranges[r.guest].end - 1;
            refused(Phase::Structure, code[last].offset, r.shape.obligation())
        })?;
        self.insts = layout
            .blocks
            .iter()
            .map(|b| match b.kind {
                Kind::Guest(g) => ranges[g].clone(),
                _ => 0..0,
            })
            .collect();
        self.preds = layout.preds();
        self.blocks = layout
            .blocks
            .iter()
            .map(|lb| PBlock {
                cond: match (lb.kind, lb.term) {
                    (Kind::Guest(g), Term::If { .. }) => conds[g].map(|c| (Branch::Guest(c), None)),
                    (Kind::Dispatch(f), Term::If { .. }) => Some((Branch::Flag(f), None)),
                    _ => None,
                },
                ..PBlock::default()
            })
            .collect();
        self.layout = layout;
        Ok(())
    }

    /// Guest blocks from `gfx10::control`, far jumps, the fetch prologue and export windows.
    #[allow(clippy::type_complexity)]
    pub(super) fn guest_blocks(
        &mut self,
    ) -> Result<
        (
            Vec<GuestBlock>,
            Vec<std::ops::Range<usize>>,
            Vec<Option<Cond>>,
        ),
        V2Error,
    > {
        let code = self.code;
        let n = code.len();
        let len = self.native.code.len();
        let end = |i: usize| code[i].offset + 4 * code[i].words.len();
        let index_of = |off: usize| code.binary_search_by_key(&off, |x| x.offset).ok();
        let before = |at: usize| {
            let k = code.partition_point(|x| x.offset < at);
            k.checked_sub(1).map(|k| &code[k])
        };
        let mut leader = vec![false; n];
        leader[0] = true;
        let mut flows = Vec::with_capacity(n);
        let mut target = vec![None; n];
        for (i, inst) in code.iter().enumerate() {
            let flow = gfx10::control(inst, len, before)?;
            let name = inst.name().unwrap_or("");
            let next_ok = i + 1 < n && code[i + 1].offset == end(i);
            match flow {
                gfx10::Flow::Next => {
                    if !next_ok {
                        return Err(self.at(i, "falls through past the decoded code"));
                    }
                }
                gfx10::Flow::Stop => {
                    if name == "s_setpc_b64" {
                        return Err(self.at(i, "s_setpc_b64 without a far-jump target"));
                    }
                }
                gfx10::Flow::Jump(t) | gfx10::Flow::Branch(t) => {
                    if name == "s_call_b64" {
                        return Err(self.at(i, "s_call_b64"));
                    }
                    if matches!(flow, gfx10::Flow::Branch(_)) {
                        if masks::branch(name).is_none() {
                            return Err(self.at(i, "unsupported conditional branch"));
                        }
                        if !next_ok {
                            return Err(self.at(i, "falls through past the decoded code"));
                        }
                    }
                    let t = index_of(t)
                        .ok_or_else(|| self.at(i, "branch target is not an instruction"))?;
                    leader[t] = true;
                    target[i] = Some(t);
                }
            }
            if !matches!(flow, gfx10::Flow::Next) && i + 1 < n {
                leader[i + 1] = true;
            }
            flows.push(flow);
        }
        for i in 0..n {
            if code[i].name() == Some("s_setpc_b64") && target[i].is_some() {
                self.far_jump(i, &leader)?;
            }
        }
        if let Some(k) = self.fetch_prologue(&leader) {
            self.special[k] = Special::Fetch;
        }
        self.patch_windows(&leader)?;
        let starts: Vec<usize> = (0..n).filter(|&i| leader[i]).collect();
        let block_of = |i: usize| starts.partition_point(|&s| s <= i) - 1;
        let mut guest = Vec::with_capacity(starts.len());
        let mut ranges = Vec::with_capacity(starts.len());
        let mut conds = Vec::with_capacity(starts.len());
        for (b, &s) in starts.iter().enumerate() {
            let e = starts.get(b + 1).copied().unwrap_or(n);
            let last = e - 1;
            let mut cond = None;
            let term = match flows[last] {
                gfx10::Flow::Next => GuestTerm::Jump(block_of(e)),
                gfx10::Flow::Stop => GuestTerm::Stop,
                gfx10::Flow::Jump(_) => GuestTerm::Jump(block_of(target[last].unwrap_or(0))),
                gfx10::Flow::Branch(_) => {
                    let (c, taken_true) = masks::branch(code[last].name().unwrap_or(""))
                        .ok_or_else(|| self.at(last, "unsupported conditional branch"))?;
                    cond = Some(c);
                    let taken = block_of(target[last].unwrap_or(0));
                    let fall = block_of(e);
                    if taken_true {
                        GuestTerm::If {
                            yes: taken,
                            no: fall,
                        }
                    } else {
                        GuestTerm::If {
                            yes: fall,
                            no: taken,
                        }
                    }
                }
            };
            let terminal =
                term == GuestTerm::Stop && (s..e).all(|i| owner_of(&code[i]) == Owner::Nop);
            guest.push(GuestBlock { term, terminal });
            ranges.push(s..e);
            conds.push(cond);
        }
        Ok((guest, ranges, conds))
    }

    /// Check the `s_getpc`/`s_add`/`s_addc` sequence feeding `setpc` and mark the jump as control; the rest lifts as data.
    fn far_jump(&mut self, setpc: usize, leader: &[bool]) -> Result<(), V2Error> {
        let code = self.code;
        let n = code[setpc].words[0] & 0xFF;
        self.special[setpc] = Special::FarJump;
        let mut k = setpc;
        for _ in 0..4 {
            let Some(p) = k.checked_sub(1) else { break };
            if code[p].offset + 4 * code[p].words.len() != code[k].offset {
                break;
            }
            let w = code[p].words[0];
            let (sdst, s0, s1) = ((w >> 16) & 0x7F, w & 0xFF, (w >> 8) & 0xFF);
            let part = match (code[p].encoding, code[p].name()) {
                (gfx10::Encoding::Sop2, Some("s_add_u32" | "s_sub_u32")) => {
                    sdst == n && s0 == n && s1 == 0xFF
                }
                (gfx10::Encoding::Sop2, Some("s_addc_u32" | "s_subb_u32")) => {
                    sdst == n + 1 && s0 == n + 1
                }
                (gfx10::Encoding::Sop1, Some("s_getpc_b64")) => sdst == n,
                _ => false,
            };
            if leader[k] && k != setpc {
                return Err(self.at(k, "branch into a far jump"));
            }
            if part && code[p].name() == Some("s_getpc_b64") {
                return Ok(());
            }
            k = p;
        }
        Err(self.at(setpc, "far jump without its s_getpc_b64"))
    }

    /// The VS fetch shape: `s_swappc_b64 s[fs:fs+1], s[fs:fs+1]` outside the root layout, at entry
    /// or after only the console's `v_nop` header words, none of them a branch target.
    fn fetch_prologue(&self, leader: &[bool]) -> Option<usize> {
        let native = self.native;
        let StageIo::Vs {
            inputs,
            fetch_sgpr: Some(fs),
            ..
        } = &native.io
        else {
            return None;
        };
        if native.stage != HwStage::Vs || inputs.iter().all(|i| i.mask & 0xF == 0) {
            return None;
        }
        let k = self.code.iter().position(|x| x.name() != Some("v_nop"))?;
        if self.code[k].name() != Some("s_swappc_b64") || leader[1..=k].iter().any(|&l| l) {
            return None;
        }
        let pair = gfx10::Operand::Scalar {
            code: *fs,
            dwords: 2,
        };
        let shape = matches!(&self.fields[k], gfx10::Fields::Sop { dst: Some(d), src, .. } if *d == pair && src[..] == [pair]);
        let fs = u32::from(*fs);
        let in_layout = native.layout.iter().any(|rp| {
            let start = u32::from(native.stage.user_sgpr(rp.user_data));
            let end = start.saturating_add(rp.sgprs);
            (start..end).contains(&fs) || (start..end).contains(&(fs + 1))
        });
        (shape && !in_layout).then_some(k)
    }

    /// §2.8.7: each export patch's window, decoded patch site and the compressed `exp` it replaces.
    fn patch_windows(&mut self, leader: &[bool]) -> Result<(), V2Error> {
        let native = self.native;
        let StageIo::Ps { patches, .. } = &native.io else {
            return Ok(());
        };
        if native.stage != HwStage::Ps {
            return Ok(());
        }
        let refuse_patch =
            |p: &crate::ExportPatch, why| refused(Phase::Lift, p.offset as usize * 4, why);
        for patch in patches {
            let site = masks::decode_patch(patch).map_err(|why| refuse_patch(patch, why))?;
            let (range, exp) =
                masks::patch_window(self.code, patch).map_err(|why| refuse_patch(patch, why))?;
            if range.clone().skip(1).any(|i| leader[i]) {
                return Err(refuse_patch(patch, "export patch window"));
            }
            if range.clone().any(|i| self.window_of[i].is_some()) {
                return Err(refuse_patch(patch, "export patch windows overlap"));
            }
            let w = self.windows.len();
            for i in range.clone() {
                self.window_of[i] = Some(w);
            }
            self.special[exp] = Special::PatchedExp(w);
            self.windows.push(Window {
                range,
                site,
                srcs: Vec::new(),
            });
        }
        Ok(())
    }

    /// Forward MODE over the layout: constant writes fold, fields that differ across paths join to unknown.
    fn modes(&mut self) -> Result<(), V2Error> {
        let n = self.layout.blocks.len();
        let has_mode_inst = self.code.iter().any(|inst| {
            matches!(
                inst.name(),
                Some("s_setreg_imm32_b32" | "s_setreg_b32" | "s_round_mode" | "s_denorm_mode")
            )
        });
        self.has_mode_inst = has_mode_inst;
        if !has_mode_inst {
            let mut modes = vec![Lat::DYNAMIC; n];
            let mut work = vec![0usize];
            modes[0] = Lat::ENTRY;
            while let Some(b) = work.pop() {
                for t in self.layout.blocks[b].term.targets() {
                    if modes[t] != Lat::ENTRY {
                        modes[t] = Lat::ENTRY;
                        work.push(t);
                    }
                }
            }
            self.modes = modes;
            return Ok(());
        }
        let mut inp: Vec<Option<Lat>> = vec![None; n];
        let mut in_work = vec![false; n];
        inp[0] = Some(Lat::ENTRY);
        in_work[0] = true;
        let mut work = vec![0usize];
        while let Some(b) = work.pop() {
            in_work[b] = false;
            let Some(mut lat) = inp[b] else { continue };
            for i in self.insts[b].clone() {
                lat = self.mode_step(i, lat)?;
            }
            for t in self.layout.blocks[b].term.targets() {
                let joined = inp[t].map_or(lat, |a| a.join(lat));
                if inp[t] != Some(joined) {
                    inp[t] = Some(joined);
                    if !in_work[t] {
                        in_work[t] = true;
                        work.push(t);
                    }
                }
            }
        }
        self.modes = inp.into_iter().map(|l| l.unwrap_or(Lat::DYNAMIC)).collect();
        Ok(())
    }

    pub(super) fn mode_step(&self, i: usize, lat: Lat) -> Result<Lat, V2Error> {
        let name = self.code[i].name().unwrap_or("");
        let next = match (name, &self.fields[i]) {
            (
                "s_setreg_imm32_b32" | "s_setreg_b32",
                gfx10::Fields::Sop {
                    imm: Some(h), src, ..
                },
            ) => match src.first() {
                Some(gfx10::Operand::Literal(v)) if name == "s_setreg_imm32_b32" => {
                    lat.setreg(*h, *v)
                }
                _ => lat.setreg_dynamic(*h),
            },
            ("s_setreg_imm32_b32" | "s_setreg_b32", _) => Err("s_setreg form"),
            ("s_round_mode" | "s_denorm_mode", gfx10::Fields::Sopp { imm }) => {
                Ok(lat.sopp(name == "s_denorm_mode", *imm))
            }
            _ => Ok(lat),
        };
        next.map_err(|why| self.at(i, why))
    }

}
