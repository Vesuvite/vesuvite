//! D: VS/PS interfaces, exports and export patch fills.
mod exports;

pub use exports::interpret_export_patch;
#[cfg(test)]
pub use exports::{export_patch_census, helper_use};
pub(super) use exports::{Exports, fill_export};
#[cfg(test)]
pub(super) use exports::export_target;

use super::super::contracts::{LiftInput, Phase, V2Error, refuse};
use super::super::ir::{
    Args, BaryKind, CvtOp, ExecMask, FpOp, FxMap, FxSet, Input, IntOp, Interp, IoAccess, IoOp,
    LaneOp, MaskOp, Module, Op, Precision, SysValue, Ty, ValueId,
};
use super::super::lift_cfg::{Implicit, Operand, Owner, SiteCx, Skeleton};
use super::{
    AbiReg, Entry, EntryAbi, SiteInfo, fill_barrier, fp_mode, fp32, layout_user_sgprs, refuse_at,
};
use crate::{HwStage, NativeProgram, PsInput, StageIo, gfx10};

/// Interpolation M0 must be PRIM_MASK; any other M0 refuses.
pub(super) const PRIM_MASK: &str = "interpolation M0 is not the primitive mask";
const SGPRS_BELOW_VCC: u8 = 106;

/// `SPI_PS_INPUT_ADDR` bits in VGPR order: VGPR count and meaning.
const PS_VGPRS: [(u8, PsVgpr); 16] = [
    (2, PsVgpr::Bary(BaryKind::PerspSample)),
    (2, PsVgpr::Bary(BaryKind::PerspCenter)),
    (2, PsVgpr::Bary(BaryKind::PerspCentroid)),
    (3, PsVgpr::Bary(BaryKind::PerspPullModel)),
    (2, PsVgpr::Bary(BaryKind::LinearSample)),
    (2, PsVgpr::Bary(BaryKind::LinearCenter)),
    (2, PsVgpr::Bary(BaryKind::LinearCentroid)),
    (1, PsVgpr::Refuse("line stipple input")),
    (1, PsVgpr::Sys(SysValue::FragCoord(0), Ty::F32)),
    (1, PsVgpr::Sys(SysValue::FragCoord(1), Ty::F32)),
    (1, PsVgpr::Sys(SysValue::FragCoord(2), Ty::F32)),
    (1, PsVgpr::Sys(SysValue::FragCoord(3), Ty::F32)),
    (1, PsVgpr::Sys(SysValue::FrontFacing, Ty::U32)),
    (1, PsVgpr::Sys(SysValue::Ancillary, Ty::U32)),
    (1, PsVgpr::Sys(SysValue::Coverage, Ty::U32)),
    (1, PsVgpr::Refuse("fixed-point position input")),
];

#[derive(Clone, Copy)]
enum PsVgpr {
    Bary(BaryKind),
    Sys(SysValue, Ty),
    Refuse(&'static str),
}

pub(super) fn ps_abi(native: &NativeProgram) -> Result<EntryAbi, V2Error> {
    let StageIo::Ps { input_addr, .. } = &native.io else {
        return Err(refuse(Phase::Lift, "stage data does not match the stage"));
    };
    let layout = layout_user_sgprs(native)?;
    let mut abi = match native.ps_user_sgprs() {
        Some(count) => {
            if count < layout || count >= SGPRS_BELOW_VCC - 1 {
                return Err(refuse(
                    Phase::Lift,
                    "PS user SGPR count disagrees with the layout",
                ));
            }
            let mut abi = EntryAbi::user_sgprs(HwStage::Ps, count, None);
            abi.sys(AbiReg::Sgpr(u16::from(count)), Ty::U32, SysValue::PrimMask);
            abi.set(
                AbiReg::Sgpr(u16::from(count) + 1),
                Entry::Refuse("scratch wave offset"),
            );
            abi
        }
        None => EntryAbi::user_sgprs(
            HwStage::Ps,
            layout,
            Some("PS SGPR above the user data without an FSSM witness"),
        ),
    };
    abi.sys(AbiReg::M0, Ty::U32, SysValue::PrimMask);
    let mut next = 0u16;
    for (bit, &(count, kind)) in PS_VGPRS.iter().enumerate() {
        if input_addr >> bit & 1 == 0 {
            continue;
        }
        for index in 0..count {
            let reg = AbiReg::Vgpr(next + u16::from(index));
            match kind {
                PsVgpr::Bary(k) => abi.sys(reg, Ty::F32, SysValue::Bary(k, index)),
                PsVgpr::Sys(v, ty) => abi.sys(reg, ty, v),
                PsVgpr::Refuse(why) => abi.set(reg, Entry::Refuse(why)),
            }
        }
        next += u16::from(count);
    }
    Ok(abi)
}

pub(super) fn vs_abi(native: &NativeProgram) -> Result<EntryAbi, V2Error> {
    let StageIo::Vs {
        inputs, fetch_sgpr, ..
    } = &native.io
    else {
        return Err(refuse(Phase::Lift, "stage data does not match the stage"));
    };
    let fetch_end = fetch_sgpr.map_or(0, |s| s.saturating_add(2));
    let count = layout_user_sgprs(native)?.max(fetch_end);
    let mut abi = EntryAbi::user_sgprs(HwStage::Vs, count, Some("VS SGPR above the user data"));
    abi.sys(AbiReg::Vgpr(0), Ty::U32, SysValue::VertexId);
    abi.set(AbiReg::Vgpr(1), Entry::Refuse("VS v1 system value"));
    abi.sys(AbiReg::Vgpr(2), Ty::U32, SysValue::PrimitiveId);
    abi.sys(AbiReg::Vgpr(3), Ty::U32, SysValue::InstanceId);
    if fetch_sgpr.is_none() {
        for i in inputs {
            for c in 0..4u8 {
                if i.mask >> c & 1 != 0 {
                    abi.set(
                        AbiReg::Vgpr(u16::from(i.vgpr.wrapping_add(c))),
                        Entry::Refuse("vertex attributes without a fetch shader"),
                    );
                }
            }
        }
    }
    Ok(abi)
}

/// One `VsInput` row the fetch shader loads: enabled channel `k` lands in `vgprs[k]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FetchRow {
    pub row: u8,
    pub vgprs: Vec<u8>,
}

fn fetch_rows_of(inputs: &[crate::VsInput]) -> Vec<FetchRow> {
    inputs
        .iter()
        .filter(|i| i.mask & 0xF != 0)
        .map(|i| FetchRow {
            row: i.row,
            vgprs: (0..4u8)
                .filter(|c| i.mask >> c & 1 != 0)
                .map(|c| i.vgpr.wrapping_add(c))
                .collect(),
        })
        .collect()
}

/// The `s_swappc_b64` fetch site layout: one effect per row, then `Dst(n)` defs in row then channel order.
pub fn fetch_rows(native: &NativeProgram) -> Result<Vec<FetchRow>, V2Error> {
    match &native.io {
        StageIo::Vs {
            inputs,
            fetch_sgpr: Some(_),
            ..
        } => Ok(fetch_rows_of(inputs)),
        _ => Err(refuse(
            Phase::Lift,
            "fetch call without a declared fetch shader",
        )),
    }
}

fn fill_fetch(native: &NativeProgram, s: &mut Skeleton, site: &SiteInfo) -> Result<(), V2Error> {
    let rows = fetch_rows(native)?;
    if rows.len() != site.effects.len() {
        return Err(refuse_at(
            site.offset,
            "fetch rows disagree with the effect slots",
        ));
    }
    let mut cx = s.cx(site.id, Owner::D);
    let lanes = cx.exec();
    let mut n = 0u8;
    for (row, &after) in rows.iter().zip(&site.effects) {
        let comps = row.vgprs.len() as u8;
        let fetch = IoOp::VertexFetch {
            row: row.row,
            comps,
        };
        let ty = fetch.result().unwrap_or(Ty::U32);
        let effect = cx.fill_effect(Op::Io(Box::new(IoAccess {
            after,
            op: fetch,
            lanes,
            guard: None,
        })))?;
        let loaded = cx.push(ty, Op::Loaded(effect));
        for k in 0..comps {
            cx.fill(
                Operand::Dst(n),
                Ty::U32,
                Op::Extract {
                    value: loaded,
                    index: k,
                },
            )?;
            n += 1;
        }
    }
    Ok(())
}

/// A hardware interpolation attribute operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Attr {
    index: u8,
    chan: u8,
    high: bool,
    /// A `pack2` input: each dword carries two packed halves; otherwise each channel is one `f32` value.
    packed: bool,
}

impl Attr {
    /// `Input::Attribute`; a packed 16-bit read counts `chan` in halves, an unpacked one reads the channel's value.
    fn input(self, f16: bool, interp: Interp) -> (Ty, Op) {
        let (ty, chan) = if f16 && self.packed {
            (Ty::F16, 2 * self.chan + u8::from(self.high))
        } else {
            (Ty::F32, self.chan)
        };
        let op = Op::Input(Input::Attribute {
            attr: self.index,
            chan,
            interp,
        });
        (ty, op)
    }
}

/// Which interpolation instruction a site is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Form {
    P1,
    P2,
    Mov(u8),
    P1llF16,
    P2F16 { high_dst: bool },
}

struct InterpSite {
    form: Form,
    attr: Attr,
    fp16: bool,
}

fn interp_site(site: &SiteInfo, inputs: &[PsInput]) -> Result<InterpSite, V2Error> {
    let at = |why| refuse_at(site.offset, why);
    let attr_of = |op: &gfx10::Operand| match *op {
        gfx10::Operand::Attr { index, chan, high } => Ok(Attr { index, chan, high, packed: false }),
        _ => Err(at("interpolation attribute operand")),
    };
    let (form, mut attr) = match (&site.fields, site.name) {
        (gfx10::Fields::Vintrp { src, attr, .. }, name) => {
            let form = match (name, *src) {
                ("v_interp_p1_f32", gfx10::Operand::Vector { .. }) => Form::P1,
                ("v_interp_p2_f32", gfx10::Operand::Vector { .. }) => Form::P2,
                ("v_interp_mov_f32", gfx10::Operand::Const(p @ 0..=2)) => Form::Mov(p),
                _ => return Err(at("interpolation form")),
            };
            (form, attr_of(attr)?)
        }
        (gfx10::Fields::Valu(v), name) => {
            if v.abs != 0 || v.neg != 0 || v.omod != 0 || v.clamp {
                return Err(at("interpolation modifiers"));
            }
            let form = match name {
                "v_interp_p1ll_f16" => Form::P1llF16,
                "v_interp_p2_f16" => Form::P2F16 {
                    high_dst: v.opsel & 8 != 0,
                },
                _ => return Err(at("interpolation form")),
            };
            (
                form,
                attr_of(v.src.first().ok_or_else(|| at("interpolation form"))?)?,
            )
        }
        _ => return Err(at("interpolation form")),
    };
    let input = inputs
        .iter()
        .find(|i| i.attr == attr.index)
        .ok_or_else(|| at("interpolated attribute the stage data does not list"))?;
    let f16 = matches!(form, Form::P1llF16 | Form::P2F16 { .. });
    // `v_interp_mov_f32 p0` returns P0's raw dword, which also carries a 16-bit input's halves.
    let raw_p0 = form == Form::Mov(2);
    if (input.fp16 != f16 && !raw_p0) || (attr.high && !f16) {
        return Err(at("interpolation width differs from the input"));
    }
    attr.packed = input.fp16 && input.pack2;
    if attr.high && !attr.packed {
        return Err(at("high half of a 16-bit input without a packed partner"));
    }
    Ok(InterpSite { form, attr, fp16: input.fp16 })
}

/// A 32-bit first half: its attribute and, when loaded, its i barycentric kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct First {
    attr: Attr,
    kind: Option<BaryKind>,
}

/// Strip interned retype demands.
fn source(m: &Module, mut v: ValueId) -> ValueId {
    while let Some(Op::Bitcast(x)) = m.values.get(v.index()).map(|x| &x.op) {
        v = *x;
    }
    v
}

fn bary_of(m: &Module, v: ValueId) -> Option<(BaryKind, u8)> {
    match m.values.get(source(m, v).index())?.op {
        Op::Sys(SysValue::Bary(k, i)) => Some((k, i)),
        _ => None,
    }
}

/// Whether `v` is PRIM_MASK through copies, phis and SGPR spills to a constant VGPR lane.
fn is_prim_mask(m: &Module, v: ValueId, seen: &mut FxSet<(ValueId, Option<u64>)>) -> bool {
    lane_is_prim_mask(m, v, None, seen)
}

/// Whether `v` (lane `lane` of `v`, when spilled) is PRIM_MASK; `lane` is set while walking a `v_writelane` chain.
fn lane_is_prim_mask(m: &Module, v: ValueId, lane: Option<u64>, seen: &mut FxSet<(ValueId, Option<u64>)>) -> bool {
    let v = source(m, v);
    if !seen.insert((v, lane)) {
        return true;
    }
    let Some(op) = m.values.get(v.index()).map(|x| &x.op) else {
        return false;
    };
    match (op, lane) {
        (Op::Sys(SysValue::PrimMask), None) => true,
        (Op::Phi(arms), _) => arms.iter().all(|&(_, a)| lane_is_prim_mask(m, a, lane, seen)),
        (Op::Lane(LaneOp::Read, a), None) => {
            let [x, k] = a.as_slice() else { return false };
            lane_const(m, *k).is_some_and(|k| lane_is_prim_mask(m, *x, Some(k), seen))
        }
        // v_writelane ignores EXEC: lane `j` becomes `x`, every other lane keeps `old`.
        (Op::Lane(LaneOp::Write, a), Some(k)) => {
            let [x, j, old] = a.as_slice() else { return false };
            match lane_const(m, *j) {
                Some(j) if j == k => lane_is_prim_mask(m, *x, None, seen),
                Some(_) => lane_is_prim_mask(m, *old, lane, seen),
                None => false,
            }
        }
        _ => false,
    }
}

/// A lane selector that folds to a constant through copies and `And`.
fn lane_const(m: &Module, v: ValueId) -> Option<u64> {
    match &m.values.get(source(m, v).index())?.op {
        Op::Bits(k) => Some(*k),
        Op::Int(IntOp::And, a) => {
            let [x, y] = a.as_slice() else { return None };
            Some(lane_const(m, *x)? & lane_const(m, *y)?)
        }
        _ => None,
    }
}

/// Every first half reaching `acc` through phis, if all are first halves.
fn firsts(m: &Module, acc: ValueId, known: &FxMap<ValueId, First>) -> Option<Vec<First>> {
    let mut out = Vec::new();
    let mut seen = FxSet::default();
    let mut stack = vec![acc];
    while let Some(v) = stack.pop() {
        let v = source(m, v);
        if !seen.insert(v) {
            continue;
        }
        if let Some(f) = known.get(&v) {
            out.push(*f);
            continue;
        }
        match &m.values.get(v.index())?.op {
            Op::Phi(arms) => stack.extend(arms.iter().map(|&(_, a)| a)),
            _ => return None,
        }
    }
    Some(out)
}

/// The interpolated kind when every first half loads i of one kind and `j` is that kind's j.
fn pair_kind(firsts: &[First], attr: Attr, j: Option<(BaryKind, u8)>) -> Option<BaryKind> {
    let (kind, 1) = j? else {
        return None;
    };
    let same = |f: &First| f.attr == attr && f.kind == Some(kind);
    (!firsts.is_empty() && firsts.iter().all(same)).then_some(kind)
}

fn check_m0(s: &mut Skeleton, site: &SiteInfo) -> Result<(), V2Error> {
    let mut cx = s.cx(site.id, Owner::D);
    let m0 = cx.read(Operand::Implicit(Implicit::M0), Ty::U32)?;
    if is_prim_mask(s.module(), m0, &mut FxSet::default()) {
        Ok(())
    } else {
        Err(refuse_at(site.offset, PRIM_MASK))
    }
}

/// The parameter `param` of `attr` as F32; a 16-bit read of an unpacked input rounds its `f32` value to a half.
fn param_f32(cx: &mut SiteCx<'_>, attr: Attr, f16: bool, param: Interp) -> ValueId {
    let (ty, op) = attr.input(f16, param);
    let mut p = cx.push(ty, op);
    if !f16 {
        return p;
    }
    if !attr.packed {
        p = narrow(cx, p);
    }
    let mode = fp32(cx.mode());
    cx.push(Ty::F32, Op::Cvt(CvtOp::Float, Args::new(&[p]), mode))
}

/// `x` (F32) rounded to F16.
fn narrow(cx: &mut SiteCx<'_>, x: ValueId) -> ValueId {
    let mode = fp_mode(cx.mode(), Precision::Half, Precision::Single);
    cx.push(Ty::F16, Op::Cvt(CvtOp::Float, Args::new(&[x]), mode))
}

/// `fma(param, w, acc)` over F32, as the hardware evaluates one half.
fn weighted(
    cx: &mut SiteCx<'_>,
    attr: Attr,
    f16: bool,
    param: Interp,
    w: ValueId,
    acc: ValueId,
) -> Op {
    let p = param_f32(cx, attr, f16, param);
    Op::Fp(FpOp::Fma, Args::new(&[p, w, acc]), fp32(cx.mode()))
}

/// First halves and `v_interp_mov_f32`: exact per-instruction values.
fn fill_first(
    s: &mut Skeleton,
    site: &SiteInfo,
    is: &InterpSite,
    known: &mut FxMap<ValueId, First>,
) -> Result<(), V2Error> {
    let attr = is.attr;
    let f16 = match is.form {
        Form::Mov(p) => {
            let interp = if p == 2 {
                Interp::Flat
            } else {
                Interp::Param(p)
            };
            let (ty, op) = attr.input(false, interp);
            let mut cx = s.cx(site.id, Owner::D);
            if !is.fp16 || attr.packed {
                return cx.fill(Operand::Dst(0), ty, op).map(drop);
            }
            // Raw P0 of an unpacked 16-bit input: the low half holds its rounded value, no partner fills the high one.
            let value = cx.push(ty, op);
            let half = narrow(&mut cx, value);
            let zero = cx.konst(Ty::U16, 0);
            return cx.fill(Operand::Dst(0), Ty::U32, Op::Compose(vec![half, zero])).map(drop);
        }
        Form::P1 => false,
        Form::P1llF16 => true,
        Form::P2 | Form::P2F16 { .. } => return Err(refuse_at(site.offset, "interpolation form")),
    };
    let mut cx = s.cx(site.id, Owner::D);
    let i = cx.read(Operand::Src(u8::from(f16)), Ty::F32)?;
    let p0 = param_f32(&mut cx, attr, f16, Interp::Flat);
    let op = weighted(&mut cx, attr, f16, Interp::Param(0), i, p0);
    let value = cx.fill(Operand::Dst(0), Ty::F32, op)?;
    if f16 {
        return Ok(());
    }
    let kind = match bary_of(s.module(), i) {
        Some((k, 0)) => Some(k),
        _ => None,
    };
    known.insert(value, First { attr, kind });
    Ok(())
}

/// Second halves: a 32-bit pair with loaded barycentrics is the interpolated input; 16-bit halves stay weighted.
fn fill_second(
    s: &mut Skeleton,
    site: &SiteInfo,
    is: &InterpSite,
    known: &FxMap<ValueId, First>,
) -> Result<(), V2Error> {
    let (f16, high_dst) = match is.form {
        Form::P2 => (false, false),
        Form::P2F16 { high_dst } => (true, high_dst),
        _ => return Err(refuse_at(site.offset, "interpolation form")),
    };
    let (j_key, acc_key) = if f16 {
        (Operand::Src(1), Operand::Src(2))
    } else {
        (Operand::Src(0), Operand::Dst(0))
    };
    let (j, acc) = {
        let mut cx = s.cx(site.id, Owner::D);
        (cx.read(j_key, Ty::F32)?, cx.read(acc_key, Ty::F32)?)
    };
    let m = s.module();
    let kind = match f16 {
        true => None,
        false => firsts(m, acc, known).and_then(|f| pair_kind(&f, is.attr, bary_of(m, j))),
    };
    let mut cx = s.cx(site.id, Owner::D);
    let op = match kind {
        Some(kind) => is.attr.input(false, Interp::Bary(kind)).1,
        None => weighted(&mut cx, is.attr, f16, Interp::Param(1), j, acc),
    };
    if !f16 {
        return cx.fill(Operand::Dst(0), Ty::F32, op).map(drop);
    }
    let sum = cx.push(Ty::F32, op);
    let mode = fp_mode(cx.mode(), Precision::Half, Precision::Half);
    let half = cx.push(Ty::F16, Op::Cvt(CvtOp::Float, Args::new(&[sum]), mode));
    let old = cx.read(Operand::Dst(0), Ty::U32)?;
    let kept = cx.push(
        Ty::U16,
        Op::Extract {
            value: old,
            index: u8::from(!high_dst),
        },
    );
    let parts = if high_dst {
        vec![kept, half]
    } else {
        vec![half, kept]
    };
    cx.fill(Operand::Dst(0), Ty::U32, Op::Compose(parts))
        .map(drop)
}

/// Lanes a pixel export writes: EXEC without helper lanes.
fn live_lanes(cx: &mut SiteCx<'_>) -> ExecMask {
    let exec = cx.exec().0;
    let helpers = cx.push(Ty::Mask, Op::Mask(MaskOp::Helpers, Args::new(&[])));
    ExecMask(cx.push(
        Ty::Mask,
        Op::Mask(MaskOp::AndN2, Args::new(&[exec, helpers])),
    ))
}

pub(super) fn lift_ps(
    raw: &LiftInput<'_>,
    s: &mut Skeleton,
    sites: &[SiteInfo],
) -> Result<(), V2Error> {
    let StageIo::Ps {
        inputs, patches, ..
    } = &raw.native.io
    else {
        return Err(refuse(Phase::Lift, "stage data does not match the stage"));
    };
    let windows = patches
        .iter()
        .map(|p| interpret_export_patch(raw.instructions, p, raw.native.wave64))
        .collect::<Result<Vec<_>, _>>()?;
    let mut known = FxMap::default();
    let mut seconds = Vec::new();
    for site in sites {
        match (&site.fields, site.name) {
            (gfx10::Fields::Exp { .. }, _) => fill_export(s, site, Exports::Ps(&windows))?,
            (gfx10::Fields::Vintrp { .. }, _) | (gfx10::Fields::Valu(_), _) => {
                let is = interp_site(site, inputs)?;
                check_m0(s, site)?;
                match is.form {
                    Form::P2 | Form::P2F16 { .. } => seconds.push((site, is)),
                    _ => fill_first(s, site, &is, &mut known)?,
                }
            }
            _ => {
                return Err(refuse_at(
                    site.offset,
                    "pixel instruction not owned by interfaces",
                ));
            }
        }
    }
    for (site, is) in seconds {
        fill_second(s, site, &is, &known)?;
    }
    Ok(())
}

pub(super) fn lift_vs(
    native: &NativeProgram,
    s: &mut Skeleton,
    sites: &[SiteInfo],
) -> Result<(), V2Error> {
    let StageIo::Vs { outputs, .. } = &native.io else {
        return Err(refuse(Phase::Lift, "stage data does not match the stage"));
    };
    for site in sites {
        match (&site.fields, site.name) {
            (gfx10::Fields::Exp { .. }, _) => fill_export(s, site, Exports::Vs(outputs))?,
            (_, "s_swappc_b64") => fill_fetch(native, s, site)?,
            (_, "s_barrier") => fill_barrier(s, site)?,
            _ => {
                return Err(refuse_at(
                    site.offset,
                    "vertex instruction not owned by interfaces",
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
