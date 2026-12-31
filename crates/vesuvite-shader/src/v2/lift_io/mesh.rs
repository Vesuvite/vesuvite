//! D: mesh outputs and `GsAllocReq`.
use super::super::contracts::{Phase, V2Error, refuse};
use super::super::ir::{Args, FxMap, FxSet, IntOp, IoAccess, IoOp, MaskOp, Module, Op, SysValue, Ty, ValueId};
use super::super::lift_cfg::{Implicit, Operand, Owner, SiteId, Skeleton};
use super::super::opt::fold::skip_mask;
use super::graphics::{Exports, fill_export};
use super::{
    AbiReg, DistancePlan, Entry, EntryAbi, EntryValue, SiteInfo, fill_barrier, layout_user_sgprs, refuse_at,
    wave_lanes,
};
use crate::{HwStage, MeshIo, NativeProgram, gfx10};

const GS_ALLOC_REQ: u16 = 9;
/// Vertex and primitive count fields of `GS_ALLOC_REQ`'s M0: `verts | prims << 12`.
const COUNT_MASK: u64 = 0x7FF;
const PRIMS_SHIFT: u64 = 12;
/// Wave index in the merged wave info SGPR: bits 24-27.
const WAVE_SHIFT: u32 = 24;
const WAVE_BITS: u32 = 4;

/// `v5` = group × group size (valid as its first lane reads it), `s3` = wave index << 24.
pub(super) fn ms_abi(native: &NativeProgram, io: &MeshIo) -> Result<EntryAbi, V2Error> {
    let count = layout_user_sgprs(native)?;
    let mut abi = EntryAbi::user_sgprs(HwStage::Ms, count, Some("MS SGPR above the user data"));
    for sgpr in 0..8 {
        abi.set(
            AbiReg::Sgpr(sgpr),
            Entry::Refuse("merged-stage system SGPR"),
        );
    }
    for vgpr in 0..5 {
        abi.set(
            AbiReg::Vgpr(vgpr),
            Entry::Refuse("merged-stage system VGPR"),
        );
    }
    abi.set(
        AbiReg::Sgpr(3),
        Entry::Value(EntryValue::int(
            IntOp::Shl,
            SysValue::WaveInGroup,
            WAVE_SHIFT,
        )),
    );
    abi.set(
        AbiReg::Vgpr(5),
        Entry::Value(EntryValue::int(
            IntOp::Mul,
            SysValue::WorkgroupId(0),
            io.threads,
        )),
    );
    Ok(abi)
}

fn fill_alloc(s: &mut Skeleton, site: &SiteInfo) -> Result<(), V2Error> {
    let gfx10::Fields::Sopp { imm } = site.fields else {
        return Err(refuse_at(site.offset, "sendmsg form"));
    };
    if imm != GS_ALLOC_REQ {
        return Err(refuse_at(site.offset, "sendmsg message"));
    }
    let [after] = site.effects[..] else {
        return Err(refuse_at(
            site.offset,
            "GS_ALLOC_REQ without one effect slot",
        ));
    };
    let mut cx = s.cx(site.id, Owner::D);
    let m0 = cx.read(Operand::Implicit(Implicit::M0), Ty::U32)?;
    let mask = cx.konst(Ty::U32, COUNT_MASK);
    let shift = cx.konst(Ty::U32, PRIMS_SHIFT);
    let vertices = cx.push(Ty::U32, Op::Int(IntOp::And, Args::new(&[m0, mask])));
    let high = cx.push(Ty::U32, Op::Int(IntOp::Lshr, Args::new(&[m0, shift])));
    let primitives = cx.push(Ty::U32, Op::Int(IntOp::And, Args::new(&[high, mask])));
    let lanes = wave_lanes(&mut cx);
    cx.fill_effect(Op::Io(Box::new(IoAccess {
        after,
        op: IoOp::GsAllocReq {
            vertices,
            primitives,
        },
        lanes,
        guard: None,
    })))?;
    Ok(())
}

/// The entry recipe value whose `Int(op, [Sys(sys), ..])` shape marks it.
fn entry_values(m: &Module, op: IntOp, sys: SysValue) -> Vec<ValueId> {
    let is_sys = |v: ValueId| {
        m.values
            .get(v.index())
            .is_some_and(|x| x.op == Op::Sys(sys))
    };
    (0..m.values.len() as u32)
        .map(ValueId)
        .filter(|&v| match &m.values[v.index()].op {
            Op::Int(o, args) => *o == op && args.as_slice().first().copied().is_some_and(is_sys),
            _ => false,
        })
        .collect()
}

/// A constant scalar source.
fn constant(op: Option<&gfx10::Operand>) -> Option<u32> {
    match *op? {
        gfx10::Operand::Literal(x) => Some(x),
        gfx10::Operand::Const(c @ 128..=192) => Some(u32::from(c) - 128),
        _ => None,
    }
}

/// A read of a wave info value whose index field sits at bit `at` that sees only that field.
fn reads_wave_index_only(name: &str, fields: &gfx10::Fields, at: u32) -> bool {
    let gfx10::Fields::Sop { src, .. } = fields else {
        return false;
    };
    let field = ((1u32 << WAVE_BITS) - 1) << at;
    match name {
        "s_bfe_u32" => constant(src.get(1)).is_some_and(|c| {
            let (offset, width) = (c & 0x1F, c >> 16 & 0x7F);
            offset >= at && offset + width <= at + WAVE_BITS
        }),
        "s_and_b32" => [constant(src.first()), constant(src.get(1))]
            .into_iter()
            .flatten()
            .any(|c| c & !field == 0),
        _ => false,
    }
}

/// Where `s_lshr_b32` by a constant moves an index field at bit `at`; its result keeps the other bits, so its readers are
/// checked at the new position. An observed SCC tests every bit, so that shift is a plain reader.
fn moves_index(name: &str, fields: &gfx10::Fields, scc: bool, at: u32) -> Option<u32> {
    let gfx10::Fields::Sop { src, .. } = fields else {
        return None;
    };
    let k = constant(src.get(1))? & 31;
    (name == "s_lshr_b32" && !scc && k <= at).then(|| at - k)
}

const GROUP: u64 = 1;
/// Wave info carried with its index field at bit `at` (at most `WAVE_SHIFT`).
fn info(at: u32) -> u64 {
    2 << at
}
const INFO: u64 = ((1 << (WAVE_SHIFT + 1)) - 1) << 1;

/// The index field positions taint `t` carries.
fn positions(t: u64) -> impl Iterator<Item = u32> {
    (0..=WAVE_SHIFT).filter(move |&a| t & info(a) != 0)
}

/// The bit-preserving arms of a copy: each lane of the result is one arm's lane, unchanged.
fn copy_arms(op: &Op) -> Option<Vec<ValueId>> {
    match op {
        Op::Bitcast(x) => Some(vec![*x]),
        Op::Select { yes, no, .. } => Some(vec![*yes, *no]),
        Op::Phi(arms) => Some(arms.iter().map(|&(_, a)| a).collect()),
        _ => None,
    }
}

/// `(copy, arm)` pairs whose arm reaches only lanes EXEC left out: the old value of a partial-EXEC overwrite, or a phi arm
/// over an EXEC-zero skip edge. As in v1, the group input kept there passes; a read of it as an operand still refuses.
fn exec_kept_arms(s: &Skeleton) -> FxSet<(ValueId, ValueId)> {
    let m = s.module();
    let mut exec_of = FxMap::default();
    let mut k = 0;
    while let Some(site) = s.site(SiteId(k)) {
        for d in site.defs.iter().filter(|d| d.lane_masked) {
            exec_of.insert(d.value, site.exec.0);
        }
        k += 1;
    }
    let strip = |mut v: ValueId| {
        while let Op::Bitcast(x) = m.values[v.index()].op {
            v = x;
        }
        v
    };
    let mut kept = FxSet::default();
    for (i, v) in m.values.iter().enumerate() {
        let id = ValueId(i as u32);
        match &v.op {
            Op::Select { condition, yes, no } if yes != no => {
                let lane_of = match &m.values[condition.index()].op {
                    Op::Mask(MaskOp::LaneBit, a) => a.as_slice().first().copied(),
                    _ => None,
                };
                if lane_of.is_some() && exec_of.get(&strip(*yes)).copied() == lane_of {
                    kept.insert((id, *no));
                }
            }
            Op::Phi(arms) => {
                kept.extend(arms.iter().filter(|&&(e, _)| skip_mask(m, e).is_some()).map(|&(_, a)| (id, a)));
            }
            _ => {}
        }
    }
    kept
}

/// The input kinds a copy arm carries into its copy.
fn arm_kinds(kept: &FxSet<(ValueId, ValueId)>, copy: ValueId, arm: ValueId) -> u64 {
    if kept.contains(&(copy, arm)) { !GROUP } else { !0 }
}

/// The entry recipe values of each input kind plus the `moved` wave info, and which inputs each value may carry unchanged
/// through copies.
fn entry_taint(
    m: &Module,
    kept: &FxSet<(ValueId, ValueId)>,
    moved: &FxMap<ValueId, u64>,
) -> (Vec<u64>, Vec<u64>) {
    let mut seeds = vec![0u64; m.values.len()];
    for v in entry_values(m, IntOp::Mul, SysValue::WorkgroupId(0)) {
        seeds[v.index()] |= GROUP;
    }
    for v in entry_values(m, IntOp::Shl, SysValue::WaveInGroup) {
        seeds[v.index()] |= info(WAVE_SHIFT);
    }
    for (&v, &t) in moved {
        seeds[v.index()] |= t;
    }
    let mut readers: Vec<Vec<(ValueId, u64)>> = vec![Vec::new(); m.values.len()];
    for (i, v) in m.values.iter().enumerate() {
        let copy = ValueId(i as u32);
        for a in copy_arms(&v.op).unwrap_or_default() {
            readers[a.index()].push((copy, arm_kinds(kept, copy, a)));
        }
    }
    let mut taint = seeds.clone();
    let mut work: Vec<ValueId> = (0..m.values.len() as u32)
        .map(ValueId)
        .filter(|v| taint[v.index()] != 0)
        .collect();
    while let Some(v) = work.pop() {
        for &(r, pass) in &readers[v.index()] {
            let t = taint[r.index()] | (taint[v.index()] & pass);
            if t != taint[r.index()] {
                taint[r.index()] = t;
                work.push(r);
            }
        }
    }
    (seeds, taint)
}

/// A site whose every definition is an unmodified copy of its own operands, so it only forwards them.
fn forwards_only(m: &Module, taint: &[u64], uses: &[ValueId], defs: &[ValueId]) -> bool {
    let arm = |a: ValueId| uses.contains(&a) || matches!(m.values[a.index()].op, Op::Bits(_));
    !defs.is_empty()
        && defs.iter().all(|d| match m.values[d.index()].op {
            Op::Bitcast(x) => arm(x),
            Op::Select { condition, yes, no } => {
                taint[condition.index()] == 0 && arm(yes) && arm(no)
            }
            _ => false,
        })
}

/// The entry input kinds `v` is a plain retype of.
fn entry_root(m: &Module, seeds: &[u64], mut v: ValueId) -> u64 {
    while let Op::Bitcast(x) = m.values[v.index()].op {
        v = x;
    }
    seeds[v.index()]
}

/// The phi and select arms that carry entry input `kind` to `read`; `None` when a retype of the input itself is read.
fn carrying_arms(
    m: &Module,
    kept: &FxSet<(ValueId, ValueId)>,
    seeds: &[u64],
    taint: &[u64],
    kind: u64,
    read: ValueId,
) -> Option<Vec<(ValueId, ValueId)>> {
    if entry_root(m, seeds, read) & kind != 0 {
        return None;
    }
    let mut seen = vec![false; m.values.len()];
    let mut work = vec![read];
    let mut arms = Vec::new();
    while let Some(v) = work.pop() {
        if std::mem::replace(&mut seen[v.index()], true) {
            continue;
        }
        let op = &m.values[v.index()].op;
        let copy = matches!(op, Op::Phi(_) | Op::Select { .. });
        for a in copy_arms(op).unwrap_or_default() {
            if taint[a.index()] & kind & arm_kinds(kept, v, a) == 0 {
                continue;
            }
            if copy && entry_root(m, seeds, a) & kind != 0 {
                arms.push((v, a));
            } else {
                work.push(a);
            }
        }
    }
    Some(arms)
}

/// A site that reads an entry input other than to forward it.
struct EntryRead {
    offset: usize,
    uses: Vec<ValueId>,
    name: String,
    fields: gfx10::Fields,
    dst: Option<ValueId>,
    scc: bool,
}

impl EntryRead {
    /// The index positions of the wave info it reads that it neither masks to the index nor moves.
    fn misread(&self, taint: &[u64]) -> u64 {
        let carried = self.uses.iter().fold(0, |t, u| t | taint[u.index()]);
        positions(carried & INFO)
            .filter(|&a| {
                !reads_wave_index_only(&self.name, &self.fields, a)
                    && (self.dst.is_none() || moves_index(&self.name, &self.fields, self.scc, a).is_none())
            })
            .fold(0, |t, a| t | info(a))
    }

    /// The wave info its destination carries when it moves every index position it reads.
    fn moved(&self, taint: &[u64]) -> Option<(ValueId, u64)> {
        let carried = self.uses.iter().fold(0, |t, u| t | taint[u.index()]) & INFO;
        let to = positions(carried)
            .map(|a| moves_index(&self.name, &self.fields, self.scc, a).map(info))
            .try_fold(0, |t, x| x.map(|x| t | x))?;
        Some((self.dst?, to)).filter(|_| carried != 0)
    }
}

/// Values a volatile effect, a branch or an EXEC mask observes (sites are not placed yet): a dead SCC tests nothing.
fn observed(m: &Module) -> Vec<bool> {
    use super::super::certify::{Effects, Roots, live_values, operands_and_guard};
    let roots = Roots { reachable: false, execs: true, effects: Effects::Volatile };
    live_values(m.values.len(), roots.of(m), |v, out| operands_and_guard(m, v, out))
}

fn entry_readers(s: &mut Skeleton, taint: &[u64], observed: &[bool]) -> Vec<EntryRead> {
    let mut reads = Vec::new();
    let mut k = 0;
    while let Some(site) = s.site(SiteId(k)) {
        let uses: Vec<ValueId> = site.uses.iter().map(|u| u.value).collect();
        let defs: Vec<ValueId> = site.defs.iter().map(|d| d.value).collect();
        let t = uses.iter().fold(0, |t, u| t | taint[u.index()]);
        if t != 0 && (!site.effects.is_empty() || !forwards_only(s.module(), taint, &uses, &defs)) {
            let dst = site.defs.iter().find(|d| d.operand == Operand::Dst(0)).map(|d| d.value);
            let scc = site.defs.iter().any(|d| d.operand == Operand::Implicit(Implicit::Scc) && observed[d.value.index()]);
            let offset = site.offset;
            let cx = s.cx(SiteId(k), Owner::D);
            let name = cx.inst().name().unwrap_or("").to_string();
            let fields = cx.fields().clone();
            reads.push(EntryRead { offset, uses, name, fields, dst, scc });
        }
        k += 1;
    }
    reads
}

/// `v5` only through `v_readfirstlane_b32`; `s3` only through its wave index bits, wherever copies and constant right
/// shifts carry them. A copy arm reaching another reader becomes `Op::Refused`, discharged only where that reader never
/// sees it.
fn check_entry_reads(s: &mut Skeleton) -> Result<(), V2Error> {
    let kept = exec_kept_arms(s);
    let mut moved: FxMap<ValueId, u64> = FxMap::default();
    let live = observed(s.module());
    let (seeds, taint, reads) = loop {
        let (seeds, taint) = entry_taint(s.module(), &kept, &moved);
        let reads = entry_readers(s, &taint, &live);
        let mut grew = false;
        for (dst, t) in reads.iter().filter_map(|r| r.moved(&taint)) {
            let at = moved.entry(dst).or_default();
            grew |= *at | t != *at;
            *at |= t;
        }
        if !grew {
            break (seeds, taint, reads);
        }
    };
    let mut refusals = Vec::new();
    for r in reads {
        let illegal = [
            (if r.name != "v_readfirstlane_b32" { GROUP } else { 0 }, "mesh group input read per lane"),
            (r.misread(&taint), "merged wave info bits outside the wave index"),
        ];
        for (kind, why) in illegal.into_iter().filter(|x| x.0 != 0) {
            for &u in r.uses.iter().filter(|u| taint[u.index()] & kind != 0) {
                let m = s.module();
                let arms = carrying_arms(m, &kept, &seeds, &taint, kind, u)
                    .ok_or_else(|| refuse_at(r.offset, why))?;
                refusals.extend(arms.into_iter().map(|(copy, arm)| (copy, arm, why)));
            }
        }
    }
    refusals.sort_by_key(|&(copy, arm, _)| (copy, arm));
    refusals.dedup_by_key(|&mut (copy, arm, _)| (copy, arm));
    for (copy, arm, why) in refusals {
        s.refuse_arm(copy, arm, why);
    }
    Ok(())
}

/// `PA_CL_VS_OUT_CNTL` fields that place distances: clip enables 0-7, cull enables 8-15, misc vector, `pos1`/`pos2`.
const DIST_ENA_MASK: u32 = 0xffff;
const CULL_ENA_SHIFT: u32 = 8;
const MISC_VEC_ENA: u32 = 1 << 21;
const CCDIST0_VEC_ENA: u32 = 1 << 22;
const CCDIST1_VEC_ENA: u32 = 1 << 23;
const DISTANCE_FIELDS: u32 = DIST_ENA_MASK | MISC_VEC_ENA | CCDIST0_VEC_ENA | CCDIST1_VEC_ENA;

/// The distance fields of `PA_CL_VS_OUT_CNTL` that `plan` implies, if every element has a hardware slot.
fn distance_cntl(plan: &DistancePlan) -> Option<u32> {
    let mask = |elems: &[(u32, u8)]| -> Option<u32> {
        elems.iter().try_fold(0u32, |m, &e| plan.slot(e).filter(|&s| s < 8).map(|s| m | 1 << s))
    };
    let (clip, cull) = (mask(&plan.clip)?, mask(&plan.cull)?);
    let all = clip | cull;
    let vec = |bit: u32, half: u32| if all >> half & 0xf != 0 { bit } else { 0 };
    Some(clip | cull << CULL_ENA_SHIFT | vec(CCDIST0_VEC_ENA, 0) | vec(CCDIST1_VEC_ENA, 4))
}

/// The stage data's distance enables must be exactly the signature's distance rows, with no misc vector before them.
pub(super) fn check_distance_cntl(clip_cntl: u32, plan: Result<DistancePlan, &'static str>) -> Result<(), V2Error> {
    let fields = clip_cntl & DISTANCE_FIELDS;
    let expected = match plan {
        Ok(plan) => distance_cntl(&plan),
        Err(_) if fields & !MISC_VEC_ENA == 0 => return Ok(()),
        Err(_) => None,
    };
    if expected != Some(fields) {
        return Err(refuse(Phase::Lift, "clip and cull distance enables disagree with the signature"));
    }
    Ok(())
}

pub(super) fn lift_ms(io: &MeshIo, s: &mut Skeleton, sites: &[SiteInfo]) -> Result<(), V2Error> {
    for site in sites {
        match (&site.fields, site.name) {
            (gfx10::Fields::Exp { .. }, _) => fill_export(s, site, Exports::Ms(&io.outputs))?,
            (_, "s_sendmsg") => fill_alloc(s, site)?,
            (_, "s_barrier") => fill_barrier(s, site)?,
            _ => {
                return Err(refuse_at(
                    site.offset,
                    "mesh instruction not owned by interfaces",
                ));
            }
        }
    }
    check_entry_reads(s)
}

#[cfg(test)]
mod tests;
