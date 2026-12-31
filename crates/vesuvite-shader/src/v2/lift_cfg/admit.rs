use super::super::ir::{FxMap, Precision};
use super::super::lift_mem;
use super::masks::{self, MODE_CLAMP_IEEE, MaskSop, mode_denorm_bits, mode_round_bits};
use crate::gfx10;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Owner {
    A,
    B,
    C,
    D,
    Nop,
    Refuse(&'static str),
}

impl Owner {
    pub(super) fn unfilled(self) -> &'static str {
        match self {
            Owner::A => "definition slot owned by A left unfilled",
            Owner::B => "definition slot owned by B left unfilled",
            Owner::C => "definition slot owned by C left unfilled",
            Owner::D => "definition slot owned by D left unfilled",
            Owner::Nop | Owner::Refuse(_) => "definition slot without a filling owner",
        }
    }
}

/// Register-level class from A's mask lattice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DefClass {
    Data,
    Mask,
    Scc,
    Mode,
}

/// Classification of SGPR definitions, keyed by instruction byte offset and operand.
#[derive(Debug, Default)]
pub struct DefClasses {
    masks: FxMap<(u32, Operand), DefClass>,
}

impl DefClasses {
    pub fn class(&self, inst: u32, operand: Operand) -> DefClass {
        self.masks
            .get(&(inst, operand))
            .copied()
            .unwrap_or(DefClass::Data)
    }
    pub fn set(&mut self, inst: u32, operand: Operand, class: DefClass) {
        self.masks.insert((inst, operand), class);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Implicit {
    Exec,
    Vcc,
    Scc,
    M0,
    CmpResult,
    LdsDirect,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Operand {
    Dst(u8),
    Src(u8),
    Carry,
    Implicit(Implicit),
    PatchSrc(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DefSpec {
    pub operand: Operand,
    pub owner: Owner,
    pub dwords: u8,
    pub class: DefClass,
    pub lane_masked: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Admission {
    pub site: Owner,
    pub defs: Vec<DefSpec>,
    /// Ordered effects at the site (one per fetched row for multi-attribute VS fetch).
    pub effects: Vec<Owner>,
    pub uses: Vec<Operand>,
}

/// How A presents a use's reaching value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Want {
    Data,
    Mask,
    Bool,
}

/// The register a use reads or a definition writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Reg {
    Op(gfx10::Operand),
    Scc,
    Exec,
    Vcc,
    M0,
    None,
}

/// One admission row with the registers behind each operand.
pub(super) struct Plan {
    pub(super) adm: Admission,
    pub(super) uses: Vec<(Operand, Reg, Want)>,
    pub(super) targets: Vec<Reg>,
    pub(super) exec: Option<MaskSop>,
}

impl Default for Plan {
    fn default() -> Self {
        Self::new(Owner::Nop)
    }
}

impl Plan {
    fn new(site: Owner) -> Self {
        Self {
            adm: Admission {
                site,
                defs: Vec::new(),
                effects: Vec::new(),
                uses: Vec::new(),
            },
            uses: Vec::new(),
            targets: Vec::new(),
            exec: None,
        }
    }
    fn reset(&mut self, site: Owner) {
        self.adm.site = site;
        self.adm.defs.clear();
        self.adm.effects.clear();
        self.adm.uses.clear();
        self.uses.clear();
        self.targets.clear();
        self.exec = None;
    }
    fn refuse(&mut self, why: &'static str) {
        self.adm.site = Owner::Refuse(why);
    }
    fn use_(&mut self, operand: Operand, reg: Reg, want: Want) {
        if !self.adm.uses.contains(&operand) {
            self.adm.uses.push(operand);
            self.uses.push((operand, reg, want));
        }
    }
    /// Source field `k`: registers are `Src(k)`; vccz and scc read `Implicit(Vcc)` and `Implicit(Scc)`.
    fn src(&mut self, k: usize, f: gfx10::Operand, want: Want) {
        match f {
            gfx10::Operand::Scalar { code, .. } if code == gfx10::NULL => {}
            gfx10::Operand::Scalar { .. } | gfx10::Operand::Vector { .. } => {
                self.use_(Operand::Src(k as u8), Reg::Op(f), want)
            }
            gfx10::Operand::Const(251) => {
                self.use_(Operand::Implicit(Implicit::Vcc), Reg::Vcc, Want::Mask)
            }
            gfx10::Operand::Const(253) => {
                self.use_(Operand::Implicit(Implicit::Scc), Reg::Scc, Want::Bool)
            }
            gfx10::Operand::Const(254) => self.refuse("lds_direct source"),
            _ => {}
        }
    }
    fn def(
        &mut self,
        operand: Operand,
        owner: Owner,
        target: Reg,
        dwords: u8,
        class: DefClass,
        lane_masked: bool,
    ) {
        self.adm.defs.push(DefSpec {
            operand,
            owner,
            dwords,
            class,
            lane_masked,
        });
        self.targets.push(target);
    }
}

/// Register dwords of a lane-mask SALU op by its own width suffix.
pub(super) fn exec_dwords(name: &str) -> u8 {
    if name.ends_with("_b64") { 2 } else { 1 }
}

pub(super) fn exec_form(name: &str) -> bool {
    [true, false]
        .into_iter()
        .any(|w| matches!(masks::mask_sop(name, w), Some(MaskSop::Exec { .. })))
}

/// The site owner by encoding and opcode, before operand classes.
pub(super) fn owner_of(inst: &gfx10::Instruction) -> Owner {
    use gfx10::Encoding as E;
    let Some(name) = inst.name() else {
        return Owner::Refuse("unknown opcode");
    };
    match inst.encoding {
        E::Sopp => match name {
            "s_nop"
            | "s_waitcnt"
            | "s_inst_prefetch"
            | "s_clause"
            | "s_waitcnt_depctr"
            | "s_sleep"
            | "s_setprio"
            | "s_icache_inv"
            | "s_ttracedata"
            | "s_wakeup"
            | "s_branch"
            | "s_endpgm"
            | "s_endpgm_saved"
            | "s_endpgm_ordered_ps_done"
            | "s_code_end" => Owner::Nop,
            n if masks::branch(n).is_some() => Owner::Nop,
            "s_barrier" | "s_sendmsg" => Owner::D,
            "s_round_mode" | "s_denorm_mode" => Owner::A,
            _ => Owner::Refuse("scalar program control"),
        },
        E::Sop1 | E::Sop2 | E::Sopc | E::Sopk => match name {
            "s_call_b64" => Owner::Refuse("s_call_b64"),
            "s_rfe_b64" => Owner::Refuse("s_rfe_b64"),
            "s_getreg_b32" => Owner::Refuse("s_getreg_b32"),
            "s_getpc_b64" | "s_setpc_b64" | "s_swappc_b64" | "s_setreg_b32"
            | "s_setreg_imm32_b32" => Owner::A,
            "s_version" => Owner::Nop,
            n if n.starts_with("s_waitcnt") => Owner::Nop,
            n if n.starts_with("s_movrel") || n.starts_with("s_set_gpr_idx") => {
                Owner::Refuse("scalar relative addressing")
            }
            n if exec_form(n) => Owner::A,
            _ => Owner::B,
        },
        E::Smem if lift_mem::owns(inst) => Owner::C,
        E::Smem if name.ends_with("_inv") || name.ends_with("_wb") => Owner::Nop,
        E::Smem => Owner::Refuse("scalar memory op"),
        E::Vop1 | E::Vop2 | E::Vopc | E::Vop3 | E::Vop3p => match name {
            "v_nop" | "v_pipeflush" | "v_clrexcp" => Owner::Nop,
            "v_swap_b32" => Owner::A,
            n if n.starts_with("v_interp_") => Owner::D,
            _ => Owner::B,
        },
        E::Vintrp | E::Exp => Owner::D,
        E::Mubuf if name.ends_with("_inv") => Owner::Nop,
        E::Mubuf | E::Mtbuf | E::Mimg | E::Ds | E::Global if lift_mem::owns(inst) => {
            Owner::C
        }
        E::Mubuf | E::Mtbuf | E::Mimg | E::Ds | E::Global => Owner::Refuse("memory op"),
        E::Flat | E::Scratch => Owner::Refuse("flat or scratch access"),
    }
}

fn reads_scc(name: &str) -> bool {
    name.starts_with("s_cselect")
        || name.starts_with("s_cmov")
        || matches!(name, "s_addc_u32" | "s_subb_u32")
}

fn reads_old_sdst(name: &str) -> bool {
    name.starts_with("s_cmov")
        || name.starts_with("s_bitset")
        || matches!(name, "s_addk_i32" | "s_mulk_i32")
}

fn writes_scc(enc: gfx10::Encoding, name: &str) -> bool {
    use gfx10::Encoding as E;
    match enc {
        E::Sopc => true,
        E::Sopk => name.starts_with("s_cmpk_") || name == "s_addk_i32",
        E::Sop2 => !["s_cselect", "s_bfm", "s_mul_i32", "s_mul_hi", "s_pack"]
            .iter()
            .any(|p| name.starts_with(p)),
        E::Sop1 => {
            ["s_not_", "s_wqm_", "s_bcnt", "s_abs_", "s_quadmask"]
                .iter()
                .any(|p| name.starts_with(p))
                || exec_form(name)
        }
        _ => false,
    }
}

/// A VALU result narrower than its dword, which keeps the other half of the destination.
fn result16(name: &str) -> bool {
    if !name.contains("16")
        || name.starts_with("v_pk_")
        || name.starts_with("v_cvt_pk")
        || name == "v_pack_b32_f16"
    {
        return false;
    }
    let mut it = name.split('_');
    let t0 = it.next();
    let t1 = it.next();
    let ty = match t1 {
        Some("cvt") => match it.next() {
            Some("norm") => it.next(),
            other => other,
        },
        _ => it.last().or(t1).or(t0),
    };
    ty.is_some_and(|t| t.ends_with("16"))
}

/// VALU definitions that keep part of the old destination (B's and D's `Dst(0)` reads).
fn reads_old_vdst(name: &str, v: &gfx10::Valu) -> bool {
    name.contains("mac_")
        || name == "v_writelane_b32"
        || name.starts_with("v_permlane")
        || name.starts_with("v_movreld")
        || name.starts_with("v_movrelsd")
        || name == "v_swaprel_b32"
        || v.dpp.is_some()
        || v.sdwa.is_some_and(|s| s.dst_unused == 2)
        || result16(name)
}

/// The register a C-owned instruction's `Dst(0)` result lands in.
fn result_reg(fields: &gfx10::Fields) -> Option<gfx10::Operand> {
    match fields {
        gfx10::Fields::Smem { data, .. } | gfx10::Fields::Buffer { data, .. } => *data,
        gfx10::Fields::Image { data, .. } => Some(*data),
        gfx10::Fields::Flat { dst, .. } | gfx10::Fields::Ds { dst, .. } => *dst,
        _ => None,
    }
}

/// `ModeState::bits` a non-B float site reads; B checks its own reads per op.
pub(super) fn d_mode_read(name: &str, fp: bool, site: Owner) -> u32 {
    if !fp || site == Owner::B {
        return 0;
    }
    // lift_io's f32 interpolation takes only `fp32(mode)`.
    if name.starts_with("v_interp_") && name.ends_with("_f32") {
        return mode_round_bits(Precision::Single)
            | mode_denorm_bits(Precision::Single)
            | MODE_CLAMP_IEEE;
    }
    masks::MODE_TRACKED
}

/// A constant lane mask operand at guest width.
pub(super) fn mask_const(f: gfx10::Operand, w64: bool) -> Option<u64> {
    let all = if w64 { u64::MAX } else { u64::from(u32::MAX) };
    let bits = match f {
        gfx10::Operand::Const(c @ 128..=192) => u64::from(c - 128),
        gfx10::Operand::Const(c @ 193..=208) => (-(i64::from(c) - 192)) as u64,
        gfx10::Operand::Literal(x) if !w64 || x >> 31 == 0 => u64::from(x),
        _ => return None,
    };
    Some(bits & all)
}

/// The first `dwords` registers of `op`: a returning atomic's result is narrower than its data operand.
pub(super) fn narrow(op: gfx10::Operand, dwords: u8) -> gfx10::Operand {
    match op {
        gfx10::Operand::Vector { reg, dwords: d } => gfx10::Operand::Vector {
            reg,
            dwords: d.min(dwords),
        },
        gfx10::Operand::Scalar { code, dwords: d } => gfx10::Operand::Scalar {
            code,
            dwords: d.min(dwords),
        },
        other => other,
    }
}

pub(super) fn plan(inst: &gfx10::Instruction, fields: &gfx10::Fields, class: &DefClasses) -> Plan {
    plan_with(inst, fields, class.class(inst.offset as u32, Operand::Dst(0)) == DefClass::Mask)
}

pub(super) fn plan_with(inst: &gfx10::Instruction, fields: &gfx10::Fields, mask_dst: bool) -> Plan {
    let mut p = Plan::default();
    plan_into(&mut p, inst, fields, mask_dst);
    p
}

pub(super) fn plan_into(
    p: &mut Plan,
    inst: &gfx10::Instruction,
    fields: &gfx10::Fields,
    mask_dst: bool,
) {
    use DefClass as K;
    use gfx10::{Encoding as E, Fields as F, Operand as G};
    let name = inst.name().unwrap_or("");
    let owner = owner_of(inst);
    p.reset(owner);
    if !matches!(owner, Owner::A | Owner::B | Owner::C | Owner::D) {
        return;
    }
    if owner == Owner::C {
        let Some(adm) = lift_mem::admission(inst, fields) else {
            p.refuse("memory op");
            return;
        };
        p.targets.extend(adm.defs.iter().map(|d| match result_reg(fields) {
            Some(r) if d.operand == Operand::Dst(0) => Reg::Op(narrow(r, d.dwords)),
            _ => Reg::None,
        }));
        p.uses.extend(
            lift_mem::operands(inst, fields)
                .into_iter()
                .map(|(op, f)| (op, Reg::Op(f), Want::Data)),
        );
        p.adm = adm;
        return;
    }
    match (inst.encoding, fields) {
        (E::Sopp, F::Sopp { .. }) => match name {
            "s_barrier" => p.adm.effects.push(Owner::D),
            "s_sendmsg" => {
                p.use_(Operand::Implicit(Implicit::M0), Reg::M0, Want::Data);
                p.adm.effects.push(Owner::D);
            }
            _ => {}
        },
        (E::Sop1 | E::Sop2 | E::Sopc | E::Sopk, F::Sop { dst, src, .. }) => {
            let dst = dst.filter(|d| {
                !matches!(
                    d,
                    G::Scalar {
                        code: gfx10::NULL,
                        ..
                    }
                )
            });
            if owner == Owner::A {
                let ms = masks::mask_sop(name, name.ends_with("_b64"));
                if let Some(ms @ MaskSop::Exec { .. }) = ms {
                    let w = exec_dwords(name);
                    p.exec = Some(ms);
                    for (k, f) in src.iter().enumerate() {
                        p.src(k, *f, Want::Mask);
                    }
                    p.use_(Operand::Implicit(Implicit::Exec), Reg::Exec, Want::Mask);
                    p.def(
                        Operand::Implicit(Implicit::Exec),
                        Owner::A,
                        Reg::Exec,
                        w,
                        K::Mask,
                        false,
                    );
                    p.def(
                        Operand::Implicit(Implicit::Scc),
                        Owner::A,
                        Reg::Scc,
                        1,
                        K::Scc,
                        false,
                    );
                } else {
                    for (k, f) in src.iter().enumerate() {
                        p.src(k, *f, Want::Data);
                    }
                }
                return;
            }
            let mask = mask_dst;
            let want = if mask { Want::Mask } else { Want::Data };
            for (k, f) in src.iter().enumerate() {
                p.src(k, *f, want);
            }
            if reads_scc(name) {
                p.use_(Operand::Implicit(Implicit::Scc), Reg::Scc, Want::Bool);
            }
            if reads_old_sdst(name)
                && let Some(d) = dst
            {
                p.use_(Operand::Dst(0), Reg::Op(d), Want::Data);
            }
            if let Some(d @ G::Scalar { dwords, .. }) = dst {
                let class = if mask { K::Mask } else { K::Data };
                p.def(Operand::Dst(0), Owner::B, Reg::Op(d), dwords, class, false);
            }
            if writes_scc(inst.encoding, name) {
                p.def(
                    Operand::Implicit(Implicit::Scc),
                    Owner::B,
                    Reg::Scc,
                    1,
                    K::Scc,
                    false,
                );
            }
        }
        (E::Vop1 | E::Vop2 | E::Vopc | E::Vop3 | E::Vop3p, F::Valu(v)) => {
            if owner == Owner::A {
                for (k, f) in v.src.iter().enumerate() {
                    p.src(k, *f, Want::Data);
                }
                if let Some(d) = v.dst {
                    p.use_(Operand::Dst(0), Reg::Op(d), Want::Data);
                }
                return;
            }
            let mask_src2 = name == "v_cndmask_b32" || name.ends_with("_co_ci_u32");
            for (k, f) in v.src.iter().enumerate() {
                let want = if k == 2 && mask_src2 {
                    Want::Mask
                } else {
                    Want::Data
                };
                p.src(k, *f, want);
            }
            if name.starts_with("v_div_fmas") {
                p.use_(Operand::Implicit(Implicit::Vcc), Reg::Vcc, Want::Mask);
            }
            if owner == Owner::D || name.starts_with("v_movrel") || name == "v_swaprel_b32" {
                p.use_(Operand::Implicit(Implicit::M0), Reg::M0, Want::Data);
            }
            if name.starts_with("v_cmpx") {
                let w = match v.dst {
                    Some(G::Scalar { dwords, .. }) => dwords,
                    _ => 1,
                };
                p.def(
                    Operand::Implicit(Implicit::CmpResult),
                    Owner::B,
                    Reg::None,
                    w,
                    K::Mask,
                    false,
                );
                p.def(
                    Operand::Implicit(Implicit::Exec),
                    Owner::A,
                    Reg::Exec,
                    w,
                    K::Mask,
                    false,
                );
                return;
            }
            let compare =
                inst.encoding == E::Vopc || inst.encoding == E::Vop3 && inst.opcode < 0x100;
            match v.dst {
                Some(d @ G::Vector { dwords, .. }) => {
                    if reads_old_vdst(name, v) {
                        p.use_(Operand::Dst(0), Reg::Op(d), Want::Data);
                    }
                    let lane = name != "v_writelane_b32";
                    p.def(Operand::Dst(0), owner, Reg::Op(d), dwords, K::Data, lane);
                }
                Some(d @ G::Scalar { code, dwords }) if code != gfx10::NULL => {
                    let class = if compare { K::Mask } else { K::Data };
                    p.def(Operand::Dst(0), Owner::B, Reg::Op(d), dwords, class, false);
                }
                _ => {}
            }
            if let Some(c @ G::Scalar { code, dwords }) = v.carry
                && code != gfx10::NULL
            {
                p.def(Operand::Carry, Owner::B, Reg::Op(c), dwords, K::Mask, false);
            }
        }
        (E::Vintrp, F::Vintrp { dst, src, .. }) => {
            p.src(0, *src, Want::Data);
            if name == "v_interp_p2_f32" {
                p.use_(Operand::Dst(0), Reg::Op(*dst), Want::Data);
            }
            p.use_(Operand::Implicit(Implicit::M0), Reg::M0, Want::Data);
            if let G::Vector { dwords, .. } = dst {
                p.def(
                    Operand::Dst(0),
                    Owner::D,
                    Reg::Op(*dst),
                    *dwords,
                    K::Data,
                    true,
                );
            }
        }
        (E::Exp, F::Exp { src, .. }) => {
            for (k, s) in src.iter().enumerate() {
                if let Some(s) = s {
                    p.src(k, *s, Want::Data);
                }
            }
            p.adm.effects.push(Owner::D);
        }
        _ => p.refuse("operand fields do not match the encoding"),
    }
}

/// Keyed on `(encoding, opcode, fields)`; C-owned rows are `lift_mem::admission`, mask-class SALU stays B's.
///
/// `Src(k)` is source field `k`, `Dst(0)` as a use is the old destination, vccz/scc read `Implicit(Vcc)`/`Implicit(Scc)`.
pub fn admit(inst: &gfx10::Instruction, fields: &gfx10::Fields, class: &DefClasses) -> Admission {
    plan(inst, fields, class).adm
}
