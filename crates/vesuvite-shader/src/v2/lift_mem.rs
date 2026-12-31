//! C: memory, provenance and binding.
mod buffer;
mod image;
mod lds;
mod provenance;
mod rt;
mod scalar;
mod unsynced;

use super::contracts::{IrPass, LiftInput, LiftStage, Phase, V2Error};
use super::ir::{
    Address, Args, DescKind, EffectId, ExecMask, FxMap, MemAccess, MemFlags, MemOp, MemSpace, Module, Op,
    Scalar, Ty, ValueId,
};
use super::lift_cfg::{
    Admission, DefClass, DefSpec, Operand, Owner, SiteCx, SiteId, Skeleton, Use,
};
use crate::NativeProgram;
use crate::gfx10::{self, Encoding, Fields};

/// Operand roles of C-owned sites; `admission` and every lifter use only these.
pub mod role {
    use super::Operand;
    /// MUBUF/MTBUF/MIMG resource, SMEM base, or GLOBAL `saddr`.
    pub const BASE: Operand = Operand::Src(0);
    pub const SOFFSET: Operand = Operand::Src(1);
    pub const SAMPLER: Operand = Operand::Src(2);
    pub const DATA: Operand = Operand::Src(3);
    pub const DATA1: Operand = Operand::Src(4);
    /// The destination's reaching value, read by d16 loads that keep the other half.
    pub const OLD: Operand = Operand::Src(5);
    pub const RESULT: Operand = Operand::Dst(0);
    /// Address dword range (one operand), or NSA address `i`.
    pub const fn addr(i: u8) -> Operand {
        Operand::Src(8 + i)
    }
}

fn register(op: gfx10::Operand) -> bool {
    match op {
        gfx10::Operand::Scalar { code, .. } => code != gfx10::NULL,
        gfx10::Operand::Vector { .. } => true,
        _ => false,
    }
}

fn dwords(op: gfx10::Operand) -> u8 {
    match op {
        gfx10::Operand::Scalar { dwords, .. } | gfx10::Operand::Vector { dwords, .. } => dwords,
        _ => 1,
    }
}

/// The destination dword whose other half a d16 load keeps: a half load's whole destination, or an odd packed load's last dword.
fn kept_dword(name: &str, fields: &Fields) -> Option<gfx10::Operand> {
    let dst = result_operand(fields)?;
    if keeps_other_half(name) {
        return Some(dst);
    }
    if !odd_d16_channels(name, fields) {
        return None;
    }
    match dst {
        gfx10::Operand::Vector { reg, dwords } if dwords > 0 => Some(gfx10::Operand::Vector {
            reg: reg + dwords - 1,
            dwords: 1,
        }),
        _ => None,
    }
}

/// Whether a packed d16 load returns an odd channel count, leaving its last dword's high half.
fn odd_d16_channels(name: &str, fields: &Fields) -> bool {
    match fields {
        Fields::Buffer { .. } if name.contains("_load_format_d16_") && !name.contains("_d16_hi_") => {
            name.ends_with("_x") || name.ends_with("_xyz")
        }
        Fields::Image {
            d16: true,
            dmask,
            tfe: false,
            lwe: false,
            ..
        } if !(name.starts_with("image_store") || name.starts_with("image_atomic") || name.starts_with("image_gather4")) => {
            dmask.count_ones().max(1) % 2 == 1
        }
        _ => false,
    }
}

/// True for d16 loads that merge into one half of their destination.
fn keeps_other_half(name: &str) -> bool {
    matches!(
        name,
        "buffer_load_ubyte_d16"
            | "buffer_load_ubyte_d16_hi"
            | "buffer_load_sbyte_d16"
            | "buffer_load_sbyte_d16_hi"
            | "buffer_load_short_d16"
            | "buffer_load_short_d16_hi"
            | "buffer_load_format_d16_hi_x"
            | "ds_read_u16_d16"
            | "ds_read_u16_d16_hi"
            | "ds_read_u8_d16"
            | "ds_read_u8_d16_hi"
            | "ds_read_i8_d16"
            | "ds_read_i8_d16_hi"
            | "global_load_short_d16"
            | "global_load_short_d16_hi"
            | "global_load_ubyte_d16"
            | "global_load_ubyte_d16_hi"
            | "global_load_sbyte_d16"
            | "global_load_sbyte_d16_hi"
    )
}

/// Register-backed uses of a C-owned instruction, by role; A resolves each to its reaching value.
pub fn operands(inst: &gfx10::Instruction, fields: &Fields) -> Vec<(Operand, gfx10::Operand)> {
    let name = inst.name().unwrap_or("");
    let mut out = Vec::new();
    let mut put = |role: Operand, op: Option<gfx10::Operand>| {
        if let Some(op) = op.filter(|&op| register(op)) {
            out.push((role, op));
        }
    };
    match fields {
        Fields::Smem { base, soffset, .. } => {
            put(role::BASE, Some(*base));
            put(role::SOFFSET, Some(*soffset));
        }
        Fields::Buffer {
            data,
            addr,
            rsrc,
            soffset,
            offen,
            idxen,
            ..
        } => {
            put(role::BASE, Some(*rsrc));
            put(role::SOFFSET, Some(*soffset));
            if *offen || *idxen {
                put(role::addr(0), Some(*addr));
            }
            if !name.contains("_load") {
                put(role::DATA, *data);
            }
        }
        Fields::Image {
            data,
            addr,
            rsrc,
            sampler,
            ..
        } => {
            put(role::BASE, Some(*rsrc));
            put(role::SAMPLER, *sampler);
            for (i, a) in addr.iter().enumerate() {
                put(role::addr(i as u8), Some(*a));
            }
            if name.starts_with("image_store") || name.starts_with("image_atomic") {
                put(role::DATA, Some(*data));
            }
        }
        Fields::Flat {
            addr, data, saddr, ..
        } => {
            put(role::BASE, *saddr);
            put(role::addr(0), *addr);
            put(role::DATA, *data);
        }
        Fields::Ds { addr, data, .. } => {
            put(role::addr(0), *addr);
            put(role::DATA, data.first().copied());
            put(role::DATA1, data.get(1).copied());
        }
        _ => {}
    }
    put(role::OLD, kept_dword(name, fields));
    out
}

fn result_operand(fields: &Fields) -> Option<gfx10::Operand> {
    match fields {
        Fields::Smem { data, .. } => *data,
        Fields::Buffer { data, .. } => *data,
        Fields::Image { data, .. } => Some(*data),
        Fields::Flat { dst, .. } => *dst,
        Fields::Ds { dst, .. } => *dst,
        _ => None,
    }
}

/// Whether C owns this instruction.
pub fn owns(inst: &gfx10::Instruction) -> bool {
    let name = inst.name().unwrap_or("");
    match inst.encoding {
        Encoding::Smem => {
            name.starts_with("s_load_dword") || name.starts_with("s_buffer_load_dword")
        }
        Encoding::Mubuf | Encoding::Mtbuf | Encoding::Mimg | Encoding::Ds | Encoding::Global => {
            !name.is_empty() && !name.ends_with("_inv")
        }
        _ => false,
    }
}

/// C's admission rows: one result definition, and effect slots (one per dword where a BDA split may be needed).
pub fn admission(inst: &gfx10::Instruction, fields: &Fields) -> Option<Admission> {
    if !owns(inst) {
        return None;
    }
    let name = inst.name().unwrap_or("");
    let lane_masked = inst.encoding != Encoding::Smem;
    let returns = match fields {
        Fields::Image { .. } => {
            !(name.starts_with("image_store") || name.starts_with("image_atomic"))
                || fields_glc(fields)
        }
        Fields::Buffer { .. } => {
            name.contains("_load") || name.contains("_atomic") && fields_glc(fields)
        }
        _ => true,
    };
    let defs = result_operand(fields)
        .filter(|_| returns)
        .map(|op| DefSpec {
            operand: role::RESULT,
            owner: Owner::C,
            dwords: result_dwords(name, fields, op),
            class: DefClass::Data,
            lane_masked,
        })
        .into_iter()
        .collect();
    let lane_only = matches!(
        name,
        "ds_swizzle_b32" | "ds_bpermute_b32" | "ds_permute_b32"
    );
    let effects = if lane_only {
        0
    } else {
        split_slots(inst, fields)
    };
    Some(Admission {
        site: Owner::C,
        defs,
        effects: vec![Owner::C; effects],
        uses: operands(inst, fields).into_iter().map(|(r, _)| r).collect(),
    })
}

/// Result dwords: MUBUF/MIMG compare-swaps share `vdata` between the (src, cmp) pair and a one-element return.
fn result_dwords(name: &str, fields: &Fields, op: gfx10::Operand) -> u8 {
    let shared = matches!(fields, Fields::Buffer { .. } | Fields::Image { .. });
    if shared && (name.contains("_atomic_cmpswap") || name.contains("_atomic_fcmpswap")) {
        (dwords(op) / 2).max(1)
    } else {
        dwords(op)
    }
}

fn fields_glc(fields: &Fields) -> bool {
    match fields {
        Fields::Buffer { cache, .. } | Fields::Image { cache, .. } | Fields::Flat { cache, .. } => {
            cache.glc
        }
        Fields::Smem { cache, .. } => cache.glc,
        _ => false,
    }
}

/// Raw dword and formatted buffer accesses may split per dword under a BDA root; `elide_rest` drops unused slots.
fn split_slots(inst: &gfx10::Instruction, fields: &Fields) -> usize {
    let name = inst.name().unwrap_or("");
    match fields {
        Fields::Buffer { data: Some(_), .. }
            if name.contains("_format_") && !name.contains("_atomic") =>
        {
            buffer::FORMAT_PIECES
        }
        Fields::Buffer { data: Some(d), .. }
            if inst.encoding == Encoding::Mubuf
                && name.contains("_dword")
                && !name.contains("_atomic") =>
        {
            usize::from(dwords(*d)).max(1)
        }
        Fields::Smem { data: Some(d), .. } if name.starts_with("s_buffer_load") => {
            usize::from(dwords(*d)).max(1)
        }
        _ => 1,
    }
}

/// Inline constant source codes as 32-bit patterns.
pub(super) fn inline_const(code: u8) -> Option<u32> {
    Some(match code {
        128..=192 => u32::from(code - 128),
        193..=208 => (-(i32::from(code) - 192)) as u32,
        240 => 0.5f32.to_bits(),
        241 => (-0.5f32).to_bits(),
        242 => 1.0f32.to_bits(),
        243 => (-1.0f32).to_bits(),
        244 => 2.0f32.to_bits(),
        245 => (-2.0f32).to_bits(),
        246 => 4.0f32.to_bits(),
        247 => (-4.0f32).to_bits(),
        248 => 0x3e22_f983,
        _ => return None,
    })
}

/// What one C site knows before its owner context is opened.
#[derive(Clone, Debug)]
pub(super) struct Facts {
    pub site: SiteId,
    pub uses: Vec<Use>,
    pub defs: Vec<(Operand, u8, ValueId)>,
    pub after: Option<EffectId>,
    pub effects: usize,
    /// EXEC reaching the site.
    pub exec: ExecMask,
    pub inst: gfx10::Instruction,
    pub fields: Fields,
    /// `unsynced::unsynced_loads` holds this scalar load.
    pub unsynced: bool,
}

impl Facts {
    pub fn new(s: &mut Skeleton, site: SiteId) -> Option<Self> {
        let st = s.site(site)?;
        let uses = st.uses.clone();
        let defs = st
            .defs
            .iter()
            .filter(|d| d.owner == Owner::C)
            .map(|d| (d.operand, d.dwords, d.value))
            .collect();
        let after = st
            .effects
            .iter()
            .find(|e| e.owner == Owner::C)
            .map(|e| e.after);
        let effects = st.effects.iter().filter(|e| e.owner == Owner::C).count();
        let exec = st.exec;
        let cx = s.cx(site, Owner::C);
        let (inst, fields) = (cx.inst().clone(), cx.fields().clone());
        Some(Self {
            site,
            uses,
            defs,
            after,
            effects,
            exec,
            inst,
            fields,
            unsynced: false,
        })
    }
    pub fn name(&self) -> &'static str {
        self.inst.name().unwrap_or("")
    }
    pub fn used(&self, role: Operand) -> Option<ValueId> {
        self.uses
            .iter()
            .find(|u| u.operand == role)
            .map(|u| u.value)
    }
}

/// Reads one source field: NULL is `None`, constants are materialized, registers are role reads.
pub(super) fn source(
    cx: &mut SiteCx<'_>,
    role: Operand,
    op: gfx10::Operand,
    ty: Ty,
) -> Result<Option<ValueId>, V2Error> {
    match op {
        gfx10::Operand::Scalar { code, .. } if code == gfx10::NULL => Ok(None),
        gfx10::Operand::Scalar { .. } | gfx10::Operand::Vector { .. } => {
            cx.read(role, ty).map(Some)
        }
        gfx10::Operand::Const(c) => {
            let bits = inline_const(c)
                .ok_or_else(|| cx.refuse(Phase::Lift, "special source as a memory operand"))?;
            Ok(Some(cx.konst(ty, u64::from(bits))))
        }
        gfx10::Operand::Literal(x) => Ok(Some(cx.konst(ty, u64::from(x)))),
        gfx10::Operand::Attr { .. } => Err(cx.refuse(Phase::Lift, "attribute as a memory operand")),
    }
}

/// A buffer `soffset`: NULL and a constant zero add nothing, so neither becomes an operand.
pub(super) fn soffset_source(
    cx: &mut SiteCx<'_>,
    op: gfx10::Operand,
) -> Result<Option<ValueId>, V2Error> {
    if constant_zero(op) {
        return Ok(None);
    }
    source(cx, role::SOFFSET, op, Ty::U32)
}

fn constant_zero(op: gfx10::Operand) -> bool {
    match op {
        gfx10::Operand::Const(c) => inline_const(c) == Some(0),
        gfx10::Operand::Literal(x) => x == 0,
        _ => false,
    }
}

/// An MTBUF access at a byte offset reads its instruction format from raw memory, so its view is a raw buffer.
pub(super) fn formatted_raw(fields: &Fields) -> bool {
    let Fields::Buffer {
        format: Some(_),
        offen,
        offset,
        soffset,
        ..
    } = fields
    else {
        return false;
    };
    let no_soffset =
        constant_zero(*soffset) || matches!(soffset, gfx10::Operand::Scalar { code, .. } if *code == gfx10::NULL);
    *offen || *offset != 0 || !no_soffset
}

pub(super) fn vec_ty(s: Scalar, n: u8) -> Ty {
    if n == 1 { Ty::S(s) } else { Ty::V(s, n) }
}

/// A plain access ordered after `after`, executed by the site's lanes.
pub(super) fn access(after: EffectId, op: MemOp, space: MemSpace, lanes: ExecMask) -> MemAccess {
    MemAccess {
        after,
        op,
        space,
        descriptor: None,
        sampler: None,
        address: Address::None,
        data: Args::new(&[]),
        result: None,
        format: None,
        dmask: 0,
        flags: MemFlags::default(),
        lanes,
        guard: None,
        view: None,
    }
}

pub(super) fn cache_flags(c: gfx10::Cache) -> MemFlags {
    MemFlags {
        glc: c.glc,
        slc: c.slc,
        dlc: c.dlc,
        ..MemFlags::default()
    }
}

/// Fill the site's result definition(s) from a whole value op of type `ty`; an odd 16-bit tail keeps the old high half.
pub(super) fn fill_result(
    cx: &mut SiteCx<'_>,
    facts: &Facts,
    ty: Ty,
    op: Op,
) -> Result<(), V2Error> {
    let total: u32 = facts.defs.iter().map(|d| u32::from(d.1)).sum();
    let bits = ty
        .bits()
        .ok_or_else(|| cx.refuse(Phase::Lift, "memory result without a width"))?;
    let (ty, op) = if bits == 32 * total {
        (ty, op)
    } else if bits + 16 == 32 * total && matches!(ty.scalar(), Some(Scalar::F16 | Scalar::U16)) {
        let s = ty.scalar().unwrap_or(Scalar::U16);
        let value = cx.push(ty, op);
        let old = cx.read(role::OLD, Ty::U32)?;
        let halves = cx.push(Ty::V(s, 2), Op::Bitcast(old));
        let kept = cx.push(Ty::S(s), Op::Extract { value: halves, index: 1 });
        let n = (bits / 16 + 1) as u8;
        (Ty::V(s, n), Op::Compose(vec![value, kept]))
    } else {
        return Err(cx.refuse(
            Phase::Lift,
            "memory result width differs from its registers",
        ));
    };
    match facts.defs.as_slice() {
        [(operand, _, _)] => cx.fill(*operand, ty, op).map(|_| ()),
        defs => {
            let whole = cx.push(ty, op);
            let raw = if ty.scalar() == Some(Scalar::U32) || ty.scalar() == Some(Scalar::F32) {
                whole
            } else {
                cx.push(vec_ty(Scalar::U32, total as u8), Op::Bitcast(whole))
            };
            let element = Ty::S(
                ty.scalar()
                    .filter(|s| s.bits() == 32)
                    .unwrap_or(Scalar::U32),
            );
            for (k, &(operand, n, _)) in defs.iter().enumerate() {
                if n != 1 {
                    return Err(cx.refuse(Phase::Lift, "split memory result of mixed widths"));
                }
                cx.fill(
                    operand,
                    element,
                    Op::Extract {
                        value: raw,
                        index: k as u8,
                    },
                )?;
            }
            Ok(())
        }
    }
}

/// Descriptor kind of a buffer access.
pub(super) fn buffer_kind(typed: bool) -> DescKind {
    if typed {
        DescKind::TypedBuffer
    } else {
        DescKind::Buffer
    }
}

/// SMEM of a program that invalidates or discards scalar cache lines may see vector stores, so each of its loads counts as GLC.
fn read_through_scalar_cache(f: &mut Facts) {
    if let Fields::Smem { cache, .. } = &mut f.fields {
        cache.glc = true;
    }
}

/// Lane C1–C5: fill every C-owned definition and effect slot.
pub struct LiftMem;

impl LiftStage for LiftMem {
    type Input = Skeleton;
    type Output = Skeleton;
    fn lift(&self, raw: &LiftInput<'_>, mut s: Skeleton) -> Result<Skeleton, V2Error> {
        let sites: Vec<SiteId> = s.sites_for(Owner::C).collect();
        let mut facts: Vec<Facts> = sites
            .iter()
            .map(|&id| {
                Facts::new(&mut s, id)
                    .ok_or_else(|| super::contracts::refuse(Phase::Lift, "missing C site"))
            })
            .collect::<Result<_, _>>()?;
        let drops_lines = |n: &str| n == "s_dcache_inv" || n.starts_with("s_dcache_discard");
        if raw.instructions.iter().any(|i| i.name().is_some_and(drops_lines)) {
            facts.iter_mut().for_each(read_through_scalar_cache);
        }
        let unsynced = unsynced::unsynced_loads(raw.instructions, raw.native.code.len());
        for f in &mut facts {
            f.unsynced = f.inst.encoding == Encoding::Smem && unsynced.contains(&f.inst.offset);
        }
        let fetches = scalar::classify(&s, raw.native, &facts)?;
        let plan = if provenance::Plan::needs_placed(s.module(), &facts) {
            s.with_placed(|m| provenance::Plan::new(m, raw.native, fetches, &facts))?
        } else {
            provenance::Plan::new(s.module(), raw.native, fetches, &facts)?
        };
        let fetches = plan.fetches();
        let code = scalar::code_loads(&s, &facts, fetches)?;
        let mut fetched = FxMap::default();
        let is_fetch = |f: &&Facts| f.defs.first().is_some_and(|d| fetches.contains_key(&d.2));
        for f in facts.iter().filter(is_fetch) {
            let mut cx = s.cx(f.site, Owner::C);
            scalar::lift(&mut cx, f, fetches, &plan, &mut fetched, &code)?;
        }
        for f in facts.iter().filter(|f| !is_fetch(f)) {
            let mut cx = s.cx(f.site, Owner::C);
            let name = f.name();
            match f.inst.encoding {
                Encoding::Smem => scalar::lift(&mut cx, f, fetches, &plan, &mut fetched, &code)?,
                Encoding::Mubuf | Encoding::Mtbuf | Encoding::Global => {
                    buffer::lift(&mut cx, f, &plan, &fetched, &code)?
                }
                Encoding::Mimg if name.contains("bvh") => rt::lift(&mut cx, f, &plan, &fetched)?,
                Encoding::Mimg => image::lift(&mut cx, f, &plan, &fetched)?,
                Encoding::Ds => lds::lift(&mut cx, f)?,
                _ => return Err(cx.refuse(Phase::Lift, "instruction not owned by C")),
            }
        }
        provenance::admit_descriptor_data(&mut s, fetches)?;
        Ok(s)
    }
}

/// F266 binding: homogeneous descriptor alternatives become one typed access keyed by `ViewKey`.
pub struct Bind<'a> {
    pub native: &'a NativeProgram,
}

impl IrPass for Bind<'_> {
    fn run(&self, module: &mut Module) -> Result<(), V2Error> {
        provenance::bind(module, self.native)
    }
}

#[cfg(test)]
mod tests;
