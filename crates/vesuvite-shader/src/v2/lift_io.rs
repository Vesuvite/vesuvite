//! D: interfaces, exports and system values into slots owned by D.
mod compute;
mod graphics;
mod mesh;
mod signature;

pub use graphics::fetch_rows;
pub use signature::{Signatures, signatures};
pub(crate) use signature::parse;

use super::contracts::{DbShaderControl, LiftInput, LiftStage, Phase, Semantic, V2Error, refuse};
use super::ir::{
    Args, EffectId, ExecMask, FpMode, Input, IntOp, Interface, Interp, IoSlot, MaskOp,
    IoComp, Op, Precision, SysValue, Ty, UserDataEntry, ValueId, Varying, Width,
};
use super::lift_alu::mode::fp_mode;
use super::lift_cfg::{ModeState, Owner, PatchSite, SiteCx, SiteId, Skeleton};
use crate::{HwStage, NativeProgram, StageIo, gfx10};

/// A hardware-initialized register at program entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AbiReg {
    Vgpr(u16),
    Sgpr(u16),
    M0,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EntryRecipe {
    UserSgpr(u8),
    Sys(Ty, SysValue),
    Refused(&'static str),
    Int(IntOp, SysValue, u32),
}

/// An entry value as a compact copyable recipe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EntryValue(EntryRecipe);

impl EntryValue {
    fn user_sgpr(n: u8) -> Self {
        Self(EntryRecipe::UserSgpr(n))
    }

    fn sys(ty: Ty, sys: SysValue) -> Self {
        Self(EntryRecipe::Sys(ty, sys))
    }

    fn refused(why: &'static str) -> Self {
        Self(EntryRecipe::Refused(why))
    }

    /// `Sys(sys) <op> Bits(bits)`, both `U32`.
    fn int(op: IntOp, sys: SysValue, bits: u32) -> Self {
        Self(EntryRecipe::Int(op, sys, bits))
    }

    /// The register value's type.
    #[cfg(test)]
    pub fn ty(&self) -> Ty {
        match self.0 {
            EntryRecipe::Sys(ty, _) => ty,
            EntryRecipe::UserSgpr(_) | EntryRecipe::Refused(_) | EntryRecipe::Int(..) => Ty::U32,
        }
    }

    #[cfg(test)]
    pub(super) fn single_op(&self) -> Option<(Ty, Op)> {
        match self.0 {
            EntryRecipe::UserSgpr(n) => Some((Ty::U32, Op::Input(Input::UserSgpr(n)))),
            EntryRecipe::Sys(ty, sys) => Some((ty, Op::Sys(sys))),
            EntryRecipe::Refused(why) => Some((Ty::U32, Op::Refused(why))),
            EntryRecipe::Int(..) => None,
        }
    }

    /// Push the recipe in order through `push`, returning the register value.
    pub fn place(&self, mut push: impl FnMut(Ty, Op) -> ValueId) -> ValueId {
        match self.0 {
            EntryRecipe::UserSgpr(n) => push(Ty::U32, Op::Input(Input::UserSgpr(n))),
            EntryRecipe::Sys(ty, sys) => push(ty, Op::Sys(sys)),
            EntryRecipe::Refused(why) => push(Ty::U32, Op::Refused(why)),
            EntryRecipe::Int(op, sys, bits) => {
                let a = push(Ty::U32, Op::Sys(sys));
                let b = push(Ty::U32, Op::Bits(u64::from(bits)));
                push(Ty::U32, Op::Int(op, Args::new(&[a, b])))
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Entry {
    Unset,
    Value(EntryValue),
    Refuse(&'static str),
}

/// What each register holds at entry. Unlisted registers are not hardware-initialized (`Bits(0)`), except
/// unlisted SGPRs when `unlisted_sgprs` names why they cannot be known.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntryAbi {
    sgprs: Vec<Entry>,
    vgprs: Vec<Entry>,
    m0: Entry,
    unlisted_sgprs: Option<&'static str>,
}

impl EntryAbi {
    /// `Ok(None)`: not hardware-initialized; `Err`: initialized but not representable.
    pub fn value(&self, reg: AbiReg) -> Result<Option<EntryValue>, V2Error> {
        let entry = match reg {
            AbiReg::Sgpr(s) => self.sgprs.get(usize::from(s)).copied().unwrap_or(Entry::Unset),
            AbiReg::Vgpr(v) => self.vgprs.get(usize::from(v)).copied().unwrap_or(Entry::Unset),
            AbiReg::M0 => self.m0,
        };
        match entry {
            Entry::Value(v) => Ok(Some(v)),
            Entry::Refuse(why) => Err(refuse(Phase::Lift, why)),
            Entry::Unset => match (reg, self.unlisted_sgprs) {
                (AbiReg::Sgpr(_), Some(why)) => Err(refuse(Phase::Lift, why)),
                _ => Ok(None),
            },
        }
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.sgprs.iter().filter(|e| !matches!(e, Entry::Unset)).count()
            + self.vgprs.iter().filter(|e| !matches!(e, Entry::Unset)).count()
            + usize::from(!matches!(self.m0, Entry::Unset))
    }

    fn set(&mut self, reg: AbiReg, entry: Entry) {
        match reg {
            AbiReg::Sgpr(s) => {
                let i = usize::from(s);
                if i >= self.sgprs.len() {
                    self.sgprs.resize(i + 1, Entry::Unset);
                }
                self.sgprs[i] = entry;
            }
            AbiReg::Vgpr(v) => {
                let i = usize::from(v);
                if i >= self.vgprs.len() {
                    self.vgprs.resize(i + 1, Entry::Unset);
                }
                self.vgprs[i] = entry;
            }
            AbiReg::M0 => self.m0 = entry,
        }
    }

    fn sys(&mut self, reg: AbiReg, ty: Ty, sys: SysValue) {
        self.set(reg, Entry::Value(EntryValue::sys(ty, sys)));
    }

    fn refused(&mut self, reg: AbiReg, why: &'static str) {
        self.set(reg, Entry::Value(EntryValue::refused(why)));
    }

    /// User data dwords `0..count` as `Input(UserSgpr(n))` in their stage's SGPRs.
    fn user_sgprs(stage: HwStage, count: u8, unlisted_sgprs: Option<&'static str>) -> Self {
        let mut abi = Self {
            sgprs: Vec::with_capacity(usize::from(count) + 8),
            vgprs: Vec::new(),
            m0: Entry::Unset,
            unlisted_sgprs,
        };
        for n in 0..count {
            let reg = AbiReg::Sgpr(u16::from(stage.user_sgpr(n)));
            abi.set(reg, Entry::Value(EntryValue::user_sgpr(n)));
        }
        abi
    }
}

/// User data dwords the root layout covers.
fn layout_user_sgprs(native: &NativeProgram) -> Result<u8, V2Error> {
    let end = native
        .layout
        .iter()
        .map(|r| u32::from(r.user_data).saturating_add(r.sgprs))
        .max()
        .unwrap_or(0);
    u8::try_from(end)
        .ok()
        .filter(|&n| n <= 32)
        .ok_or_else(|| refuse(Phase::Lift, "root layout beyond the user SGPRs"))
}

/// Entry registers of `native` at guest width `wave`.
pub fn entry_abi(native: &NativeProgram, wave: Width) -> Result<EntryAbi, V2Error> {
    let width = if native.wave64 {
        Width::W64
    } else {
        Width::W32
    };
    if width != wave {
        return Err(refuse(
            Phase::Lift,
            "entry ABI width differs from the program",
        ));
    }
    match (native.stage, &native.io) {
        (HwStage::Vs, StageIo::Vs { .. }) => graphics::vs_abi(native),
        (HwStage::Ps, StageIo::Ps { .. }) => graphics::ps_abi(native),
        (HwStage::Cs, StageIo::Cs(io)) => compute::cs_abi_checked(native, io),
        (HwStage::Ms, StageIo::Ms(io)) => mesh::ms_abi(native, io),
        (HwStage::Ls | HwStage::Hs | HwStage::Es | HwStage::Gs, _) => {
            Err(refuse(Phase::Lift, "stage not supported"))
        }
        _ => Err(refuse(Phase::Lift, "stage data does not match the stage")),
    }
}

/// D's reflection: the signatures and the launch shape the stage data fixes.
#[derive(Debug, Default)]
pub struct IoReflection {
    pub signatures: Signatures,
    pub workgroup_size: Option<[u32; 3]>,
    pub lds_bytes: u32,
    /// `(max_vertices, max_primitives, topology)`.
    pub mesh: Option<(u32, u32, u8)>,
}

pub fn reflect(raw: &LiftInput<'_>) -> Result<IoReflection, V2Error> {
    let signatures = signatures(raw.container)?;
    let mut out = IoReflection {
        signatures,
        ..IoReflection::default()
    };
    match &raw.native.io {
        StageIo::Cs(io) => {
            out.workgroup_size = Some(io.threads);
            out.lds_bytes = io.lds_bytes();
        }
        StageIo::Ms(io) => {
            let outputs: Vec<IoSlot> = out.signatures.outputs.iter().map(|s| io_slot(s, false)).collect();
            mesh::check_distance_cntl(io.clip_cntl, distance_plan(&outputs))?;
            out.workgroup_size = Some([io.threads, 1, 1]);
            out.lds_bytes = io.lds_bytes;
            out.mesh = Some((io.max_vertices, io.max_primitives, io.topology));
        }
        _ => {}
    }
    Ok(out)
}

fn io_slot(s: &Semantic, flat: bool) -> IoSlot {
    IoSlot {
        kind: s.kind,
        row: s.row,
        location: s.location,
        component: s.component,
        comps: s.cols,
        comp: IoComp::from_d3d(s.comp),
        per_primitive: s.per_primitive,
        interp: flat.then_some(Interp::Flat),
        semantic: Some((s.name.clone(), s.index)),
    }
}

impl IoReflection {
    /// The module interface; PS inputs the stage data marks flat carry `Interp::Flat`.
    pub fn interface(&self, native: &NativeProgram) -> Interface {
        let flat = |s: &Semantic| match &native.io {
            StageIo::Ps { inputs, .. } => {
                inputs.iter().any(|i| i.flat && u32::from(i.row) == s.row)
            }
            _ => false,
        };
        let sig = &self.signatures;
        let primitive_base = primitive_base(&sig.outputs);
        let elements: Vec<(u32, bool)> = match &native.io {
            StageIo::Ps { .. } => sig.inputs.iter().map(|s| (s.location, false)).collect(),
            _ => sig
                .outputs
                .iter()
                .map(|s| (s.location, false))
                .chain(sig.primitive_outputs.iter().map(|s| (primitive_base + s.location, true)))
                .collect(),
        };
        Interface {
            inputs: sig.inputs.iter().map(|s| io_slot(s, flat(s))).collect(),
            outputs: sig.outputs.iter().map(|s| io_slot(s, false)).collect(),
            primitive_outputs: sig
                .primitive_outputs
                .iter()
                .map(|s| IoSlot {
                    location: primitive_base + s.location,
                    ..io_slot(s, false)
                })
                .collect(),
            mesh: self.mesh,
            varyings: varyings(&native.io, primitive_base, &elements),
            user_data: user_data_map(&native.layout),
            persistent_table: persistent_table(native),
            db_shader_control: match native.io {
                StageIo::Ps { db_shader_control, .. } => DbShaderControl(db_shader_control),
                _ => DbShaderControl::default(),
            },
        }
    }
}

/// Every user-data dword the root layout covers, by index: dword `k` of a parameter sits at `user_data + k`.
pub(super) fn user_data_map(layout: &[crate::RootParam]) -> Vec<UserDataEntry> {
    let mut out: Vec<UserDataEntry> = layout
        .iter()
        .flat_map(|rp| {
            (0..rp.sgprs).map(move |k| UserDataEntry {
                index: u32::from(rp.user_data) + k,
                slot: rp.slot,
                root: rp.root,
                dword: k,
            })
        })
        .collect();
    out.sort_by_key(|u| u.index);
    out
}

fn persistent_table(native: &NativeProgram) -> Option<u8> {
    const MOST_OF_A_TRANSIENT_ONE: u32 = 99;
    const ENTRY_DWORDS: u32 = vesuvite_gpu_abi::view_record::VIEW_WORDS as u32;
    let tables = || native.layout.iter().filter(|rp| rp.root == crate::RootType::Table);
    let last_entry = tables().filter(|rp| rp.slot == 0).map(|rp| rp.table_offset_dwords / ENTRY_DWORDS).max()?;
    (last_entry >= MOST_OF_A_TRANSIENT_ONE || tables().any(|rp| rp.slot == 1)).then_some(0)
}

/// Per-primitive locations follow every generic per-vertex row, so the two never alias.
fn primitive_base(outputs: &[Semantic]) -> u32 {
    outputs
        .iter()
        .filter(|s| s.kind == 0)
        .map(|s| s.row + 1)
        .max()
        .unwrap_or(0)
}

/// VS/MS `exp param<n>` and PS `attr<n>` rows (mesh `param` bit 7: a primitive row); `pack2` lands on its lead row.
/// Identical rows count once; a param on two rows, or more params on one row than it has signature `elements`, map nowhere.
fn varyings(io: &StageIo, primitive_base: u32, elements: &[(u32, bool)]) -> Vec<Varying> {
    let listed: Vec<Varying> = match io {
        StageIo::Vs { outputs, .. } => outputs.iter().map(|o| (o.param, o.row)).collect::<Vec<_>>(),
        StageIo::Ms(io) => io.outputs.iter().map(|o| (o.param, o.row)).collect(),
        StageIo::Ps { inputs, .. } => inputs.iter().map(|i| (i.attr, i.row)).collect(),
        _ => Vec::new(),
    }
    .into_iter()
    .map(|(param, row)| {
        let per_primitive = param & 0x80 != 0;
        let row = u32::from(row);
        Varying {
            param: param & 0x7f,
            location: if per_primitive { primitive_base + row } else { row },
            per_primitive,
        }
    })
    .collect();
    let mut rows: Vec<Varying> = Vec::new();
    for v in listed {
        if !rows.contains(&v) {
            rows.push(v);
        }
    }
    let on_one_row: Vec<Varying> = rows.iter().copied().filter(|p| rows.iter().filter(|q| q.param == p.param).count() == 1).collect();
    let row = |v: &Varying| (v.location, v.per_primitive);
    let owned = |p: &Varying| {
        let sharers = on_one_row.iter().filter(|q| row(q) == row(p)).count();
        sharers == 1 || sharers <= elements.iter().filter(|&&e| e == row(p)).count()
    };
    on_one_row.iter().copied().filter(owned).collect()
}

/// Combined clip and cull distances every Vulkan device supports (`maxCombinedClipAndCullDistances`).
const MAX_DISTANCES: usize = 8;

/// Where a vertex or mesh entry's distances live: `pos1..` export the distance rows in row order.
#[derive(Debug, Default, PartialEq, Eq)]
pub(in crate::v2) struct DistancePlan {
    pub rows: Vec<u32>,
    /// `(row, column)` of each `ClipDistance` / `CullDistance` element, in array order.
    pub clip: Vec<(u32, u8)>,
    pub cull: Vec<(u32, u8)>,
}

impl DistancePlan {
    /// Hardware distance slot of `(row, column)`: `pos<1 + rank of row>` channel `column`.
    pub fn slot(&self, (row, col): (u32, u8)) -> Option<u32> {
        let rank = self.rows.iter().position(|&r| r == row)?;
        Some(4 * rank as u32 + u32::from(col))
    }
}

/// The distance layout of `outputs`; a misc vector (layer, viewport, rate) would take `pos1` first.
pub(in crate::v2) fn distance_plan(outputs: &[IoSlot]) -> Result<DistancePlan, &'static str> {
    let mut plan = DistancePlan::default();
    for s in outputs {
        let Some((name, _)) = &s.semantic else {
            continue;
        };
        let is = |n: &str| name.eq_ignore_ascii_case(n);
        let elems = if is("SV_ClipDistance") {
            &mut plan.clip
        } else if is("SV_CullDistance") {
            &mut plan.cull
        } else if is("SV_Position") || !name.get(..3).is_some_and(|p| p.eq_ignore_ascii_case("SV_")) {
            continue;
        } else {
            return Err("position exports beside a misc vector output");
        };
        elems.extend((s.component..s.component + s.comps).map(|c| (s.location, c)));
        plan.rows.push(s.location);
    }
    plan.clip.sort_unstable();
    plan.cull.sort_unstable();
    plan.rows.sort_unstable();
    plan.rows.dedup();
    let overlap = plan.clip.iter().any(|e| plan.cull.contains(e));
    if overlap || plan.clip.len() + plan.cull.len() > MAX_DISTANCES {
        return Err("distance layout");
    }
    Ok(plan)
}

/// Single-precision FP mode of a site.
fn fp32(mode: ModeState) -> FpMode {
    fp_mode(mode, Precision::Single, Precision::Single)
}

/// Lanes of a wave-level op: every lane the wave launched, never EXEC.
fn wave_lanes(cx: &mut SiteCx<'_>) -> ExecMask {
    ExecMask(cx.push(Ty::Mask, Op::Mask(MaskOp::Launch, Args::new(&[]))))
}

/// What D knows about one site before borrowing it mutably.
struct SiteInfo {
    id: SiteId,
    name: &'static str,
    fields: gfx10::Fields,
    /// Tokens D's effect slots are ordered after, in order.
    effects: Vec<EffectId>,
    offset: usize,
    patch: Option<PatchSite>,
}

fn site_info(s: &mut Skeleton, id: SiteId) -> Result<SiteInfo, V2Error> {
    let site = s
        .site(id)
        .ok_or_else(|| refuse(Phase::Lift, "unknown site"))?;
    let effects = site
        .effects
        .iter()
        .filter(|e| e.owner == Owner::D)
        .map(|e| e.after)
        .collect();
    let (offset, patch) = (site.offset, site.patch);
    let cx = s.cx(id, Owner::D);
    let name = cx.inst().name().unwrap_or("");
    Ok(SiteInfo {
        id,
        name,
        fields: cx.fields().clone(),
        effects,
        offset,
        patch,
    })
}

fn refuse_at(offset: usize, obligation: &'static str) -> V2Error {
    V2Error::Refused(super::contracts::Refusal {
        phase: Phase::Lift,
        offset: Some(offset),
        obligation,
        pass: None,
    })
}

/// Fill a barrier or other wave-level effect.
fn fill_barrier(s: &mut Skeleton, site: &SiteInfo) -> Result<(), V2Error> {
    let [after] = site.effects[..] else {
        return Err(refuse_at(site.offset, "barrier without one effect slot"));
    };
    let mut cx = s.cx(site.id, Owner::D);
    let lanes = wave_lanes(&mut cx);
    cx.fill_effect(Op::Io(Box::new(super::ir::IoAccess {
        after,
        op: super::ir::IoOp::Barrier {
            scope: super::ir::BarrierScope::Workgroup,
        },
        lanes,
        guard: None,
    })))?;
    Ok(())
}

pub struct LiftIo;

impl LiftStage for LiftIo {
    type Input = Skeleton;
    type Output = Skeleton;
    fn lift(&self, raw: &LiftInput<'_>, mut s: Skeleton) -> Result<Skeleton, V2Error> {
        let ids: Vec<SiteId> = s.sites_for(Owner::D).collect();
        let mut sites = Vec::with_capacity(ids.len());
        for id in ids {
            sites.push(site_info(&mut s, id)?);
        }
        match (raw.native.stage, &raw.native.io) {
            (HwStage::Vs, StageIo::Vs { .. }) => graphics::lift_vs(raw.native, &mut s, &sites)?,
            (HwStage::Ps, StageIo::Ps { .. }) => graphics::lift_ps(raw, &mut s, &sites)?,
            (HwStage::Cs, StageIo::Cs(_)) => compute::lift_cs(&mut s, &sites)?,
            (HwStage::Ms, StageIo::Ms(io)) => mesh::lift_ms(io, &mut s, &sites)?,
            (HwStage::Ls | HwStage::Hs | HwStage::Es | HwStage::Gs, _) => {
                return Err(refuse(Phase::Lift, "stage not supported"));
            }
            _ => return Err(refuse(Phase::Lift, "stage data does not match the stage")),
        }
        Ok(s)
    }
}

#[cfg(test)]
pub(super) mod tests;
