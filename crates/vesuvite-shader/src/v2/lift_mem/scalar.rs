//! C: SMEM accesses. Scalar loads execute once per wave, independent of EXEC.
use super::super::contracts::{Phase, Refusal, V2Error};
use super::super::ir::{
    Address, Args, CodeConsts, DescKind, EffectId, FxMap, IntOp, LaneOp, MemAccess, MemOp, MemSpace, Op,
    Scalar, Ty, ValueId,
};
use super::super::cfg::BlockId;
use super::super::lift_cfg::{SiteCx, SiteId, Skeleton};
use super::buffer::{VSharp, pointer_guard};
use super::provenance::{
    CodeAddress, CodeArm, CodeTerm, Fetch, FetchMemo, Fetched, Origin, PC_ARM_AS_DATA, Plan, classify_fetch_with,
    code_address, desc_word, entry_index, fetch_provenance,
};
use super::{Facts, access, cache_flags, fill_result, role, soffset_source, source, vec_ty};
use crate::NativeProgram;
use crate::gfx10::{Encoding, Fields};

fn is_pointer_load(f: &Facts) -> bool {
    f.inst.encoding == Encoding::Smem && f.name().starts_with("s_load_dword")
}

/// Find the `s_load`s that fetch descriptor words from a table or heap root.
pub(super) fn classify(
    s: &Skeleton,
    native: &NativeProgram,
    facts: &[Facts],
) -> Result<FxMap<ValueId, Fetch>, V2Error> {
    let mut out = FxMap::default();
    let mut memo = FetchMemo::default();
    for f in facts.iter().filter(|f| is_pointer_load(f)) {
        let Fields::Smem {
            data: Some(data),
            offset,
            ..
        } = f.fields
        else {
            continue;
        };
        let (Some(base), Some(&(_, _, def))) = (f.used(role::BASE), f.defs.first()) else {
            continue;
        };
        let refusal = |obligation| {
            V2Error::Refused(Refusal {
                phase: Phase::Lift,
                offset: Some(f.inst.offset),
                obligation,
                pass: None,
            })
        };
        if let Some(fetch) =
            classify_fetch_with(s.module(), native, base, offset, super::dwords(data), &mut memo)
                .map_err(refusal)?
        {
            out.insert(def, fetch);
        }
    }
    Ok(out)
}

/// `s_load` and GLOBAL loads from a PC-relative address, and the code-image table they read.
#[derive(Default)]
pub(super) struct CodeLoads {
    sites: FxMap<SiteId, CodeAddress>,
    table: Option<CodeConsts>,
}

/// The 64-bit address a GLOBAL access forms before its offsets: `saddr`, else the VGPR pair.
fn global_base(f: &Facts) -> Option<ValueId> {
    f.used(role::BASE).or_else(|| f.used(super::role::addr(0)))
}

/// Find the `s_load` and GLOBAL accesses whose base is a program counter plus offsets.
pub(super) fn code_loads(
    s: &Skeleton,
    facts: &[Facts],
    fetches: &FxMap<ValueId, Fetch>,
) -> Result<CodeLoads, V2Error> {
    let mut out = CodeLoads {
        sites: FxMap::default(),
        table: s.module().code_consts.clone(),
    };
    for f in facts {
        let base = if is_pointer_load(f) {
            if f.defs.first().is_some_and(|d| fetches.contains_key(&d.2)) {
                continue;
            }
            f.used(role::BASE)
        } else if f.inst.encoding == Encoding::Global {
            global_base(f)
        } else {
            continue;
        };
        let Some(base) = base else {
            continue;
        };
        let refusal = |obligation| {
            V2Error::Refused(Refusal {
                phase: Phase::Lift,
                offset: Some(f.inst.offset),
                obligation,
                pass: None,
            })
        };
        let lanes = (f.inst.encoding == Encoding::Global).then_some(f.exec.0);
        if let Some(a) = code_address(s.module(), base, lanes).map_err(refusal)? {
            if f.inst.encoding == Encoding::Global && !f.name().starts_with("global_load_") {
                return Err(refusal("write to a PC-relative address"));
            }
            out.sites.insert(f.site, a);
        }
    }
    Ok(out)
}

/// A PC-relative byte offset into the code table: a constant, or `x` bytes past the dword-aligned `constant`.
enum CodeOffset {
    Constant(i64),
    Dynamic { x: ValueId, constant: i32 },
}

/// `pc + constant + offset + dynamic + extra` relative to the table base; dynamic terms add modulo 2^32.
fn code_offset(
    cx: &mut SiteCx<'_>,
    at: CodeAddress,
    table: &CodeConsts,
    offset: i32,
    extra: Option<ValueId>,
) -> Result<CodeOffset, V2Error> {
    let rel = i64::from(at.pc)
        .wrapping_add(at.constant)
        .wrapping_add(i64::from(offset))
        - i64::from(table.base);
    let lo = at.dynamic.as_ref().map(|t| code_term(cx, t, Place::Site));
    let terms: Vec<ValueId> = lo.into_iter().chain(extra).collect();
    let Some((&first, rest)) = terms.split_first() else {
        return Ok(CodeOffset::Constant(rel));
    };
    let mut x = first;
    for &t in rest {
        x = cx.push(Ty::U32, Op::Int(IntOp::Add, Args::new(&[x, t])));
    }
    let low = rel.rem_euclid(4);
    let constant = i32::try_from(rel - low)
        .map_err(|_| cx.refuse(Phase::Lift, "PC-relative offset out of range"))?;
    if low != 0 {
        let k = cx.konst(Ty::U32, low as u64);
        x = cx.push(Ty::U32, Op::Int(IntOp::Add, Args::new(&[x, k])));
    }
    Ok(CodeOffset::Dynamic { x, constant })
}

/// `n` table dwords from the dword holding byte `x` past `constant`, as one `MemSpace::CodeConst` read.
fn code_words(
    cx: &mut SiteCx<'_>,
    mut a: MemAccess,
    x: ValueId,
    constant: i32,
    n: u8,
) -> Result<EffectId, V2Error> {
    let mask = cx.konst(Ty::U32, u64::from(!3u32));
    let aligned = cx.push(Ty::U32, Op::Int(IntOp::And, Args::new(&[x, mask])));
    a.space = MemSpace::CodeConst;
    a.flags = Default::default();
    a.result = Some(vec_ty(Scalar::U32, n));
    a.address = Address::Offset {
        index: None,
        offset: Some(aligned),
        soffset: None,
        constant,
    };
    cx.fill_effect(Op::Mem(Box::new(a)))
}

/// A PC-relative GLOBAL load of `bytes`: the exact code-image bytes as little-endian dwords, or `None` off the table.
pub(super) fn code_global(
    cx: &mut SiteCx<'_>,
    f: &Facts,
    code: &CodeLoads,
    voffset: Option<ValueId>,
    offset: i32,
    bytes: u32,
) -> Result<Option<Vec<ValueId>>, V2Error> {
    let Some(at) = code.sites.get(&f.site).cloned() else {
        return Ok(None);
    };
    let table = (code.table.as_ref())
        .ok_or_else(|| cx.refuse(Phase::Lift, "PC-relative load without a code table"))?;
    let n = bytes.div_ceil(4) as u8;
    match code_offset(cx, at, table, offset, voffset)? {
        CodeOffset::Constant(rel) => {
            if rel < 0 {
                return Err(cx.refuse(Phase::Lift, "constant PC-relative load inside the instruction stream"));
            }
            let byte = |k: i64| {
                let w = table.words.get(((rel + k) / 4) as usize)?;
                Some((w >> (8 * ((rel + k) % 4))) as u8)
            };
            let image: Option<Vec<u8>> = (0..i64::from(bytes)).map(byte).collect();
            let image = image
                .ok_or_else(|| cx.refuse(Phase::Lift, "constant PC-relative load past the code image"))?;
            elide_all(cx, f, 0)?;
            Ok(Some(
                image
                    .chunks(4)
                    .map(|c| {
                        let w = c.iter().rev().fold(0u32, |w, &b| w << 8 | u32::from(b));
                        cx.konst(Ty::U32, u64::from(w))
                    })
                    .collect(),
            ))
        }
        CodeOffset::Dynamic { x, constant } => {
            let after = f
                .after
                .ok_or_else(|| cx.refuse(Phase::Lift, "global access without an effect slot"))?;
            let a = access(after, MemOp::Load, MemSpace::CodeConst, cx.exec());
            let eff = code_words(cx, a, x, constant, n + 1)?;
            elide_all(cx, f, 1)?;
            let raw = cx.push(Ty::V(Scalar::U32, n + 1), Op::Loaded(eff));
            let words: Vec<ValueId> = (0..=n)
                .map(|k| cx.push(Ty::U32, Op::Extract { value: raw, index: k }))
                .collect();
            Ok(Some(
                (0..usize::from(n))
                    .map(|k| {
                        let args = Args::new(&[words[k + 1], words[k], x]);
                        cx.push(Ty::U32, Op::Int(IntOp::AlignByte, args))
                    })
                    .collect(),
            ))
        }
    }
}

/// One `U32` per fetched dword: the `DescWord` it reads, or an opaque zero `admit_descriptor_data` keeps unread.
fn desc_words(cx: &mut SiteCx<'_>, fetch: &Fetch, desc: ValueId, kind: DescKind, n: u8) -> Vec<ValueId> {
    let first = (fetch.constant.rem_euclid(32) / 4) as u32;
    (0..u32::from(n))
        .map(|k| match desc_word(kind, first + k) {
            Some(word) => cx.push(Ty::U32, Op::DescWord { desc, word }),
            None => cx.konst(Ty::U32, 0),
        })
        .collect()
}

fn elide_all(cx: &mut SiteCx<'_>, f: &Facts, from: usize) -> Result<(), V2Error> {
    for _ in from..f.effects {
        cx.elide_effect()?;
    }
    Ok(())
}

/// SMEM: descriptor fetches materialize descriptors; other loads are wave-level reads.
pub(super) fn lift(
    cx: &mut SiteCx<'_>,
    f: &Facts,
    fetches: &FxMap<ValueId, Fetch>,
    plan: &Plan,
    fetched: &mut Fetched,
    code: &CodeLoads,
) -> Result<(), V2Error> {
    let &Fields::Smem {
        data: Some(data),
        base,
        offset,
        soffset,
        cache,
    } = &f.fields
    else {
        return Err(cx.refuse(Phase::Lift, "scalar load without data"));
    };
    let n = super::dwords(data);
    let name = f.name();
    let soffset = soffset_source(cx, soffset)?;
    let def = f.defs.first().map(|d| d.2);
    if let Some(fetch) = def.and_then(|d| fetches.get(&d)) {
        let def = def.unwrap_or(ValueId(0));
        let k = entry_index(cx, fetch, soffset)?;
        for &(kind, resource) in plan.needs.get(&def).into_iter().flatten() {
            let desc = cx.push(
                Ty::Desc(kind),
                Op::Descriptor(fetch_provenance(fetch, k, resource)),
            );
            fetched.insert((def, kind, resource), desc);
        }
        elide_all(cx, f, 0)?;
        let words = plan
            .data
            .get(&def)
            .map(|&kind| desc_words(cx, fetch, fetched[&(def, kind.0, kind.1)], kind.0, n))
            .unwrap_or_default();
        let op = match words[..] {
            [] => Op::Bits(0),
            [one] => Op::Bitcast(one),
            _ => Op::Compose(words),
        };
        return fill_result(cx, f, vec_ty(Scalar::U32, n), op);
    }
    let after = f
        .after
        .ok_or_else(|| cx.refuse(Phase::Lift, "scalar load without an effect slot"))?;
    let result = vec_ty(Scalar::U32, n);
    let mut a = access(after, MemOp::Load, MemSpace::Scalar, cx.exec());
    a.flags = cache_flags(cache);
    a.result = Some(result);
    if name.starts_with("s_buffer_load") {
        let (origin, use_) = plan
            .origin(f.site, role::BASE)
            .ok_or_else(|| cx.refuse(Phase::Lift, "scalar buffer resource not traced"))?;
        let desc = super::provenance::materialize(cx, origin, *use_, fetches, fetched, false)?;
        a.descriptor = Some(desc);
        a.flags.inferred_kind = !super::provenance::declared(origin, fetches);
        a.flags.unsynced = f.unsynced;
        if let &Origin::Root { bits, dword3, .. } = origin {
            return root_buffer(cx, f, a, bits, dword3, offset, soffset, n);
        }
        a.address = Address::Offset {
            index: None,
            offset: None,
            soffset,
            constant: offset,
        };
    } else if let Some(at) = code.sites.get(&f.site).cloned() {
        return code_load(cx, f, a, at, code.table.as_ref(), offset, soffset, n);
    } else if plan.origin(f.site, role::BASE).is_some() {
        // The host binds a root descriptor as a buffer; an `s_load` through its address would read words it never fills.
        return Err(cx.refuse(Phase::Lift, "a descriptor word read as data"));
    } else {
        let address = source(cx, role::BASE, base, Ty::U64)?
            .ok_or_else(|| cx.refuse(Phase::Lift, "scalar load from a null base"))?;
        a.guard = Some(pointer_guard(
            cx,
            address,
            soffset,
            i64::from(offset),
            4 * u32::from(n),
        ));
        a.address = Address::Pointer {
            address,
            offset: soffset,
            constant: offset,
        };
    }
    let eff = cx.fill_effect(Op::Mem(Box::new(a)))?;
    elide_all(cx, f, 1)?;
    fill_result(cx, f, result, Op::Loaded(eff))
}

/// `s_buffer_load` through a descriptor built around a root address: one guarded read per dword.
fn root_buffer(
    cx: &mut SiteCx<'_>,
    f: &Facts,
    template: super::super::ir::MemAccess,
    bits: u32,
    dword3: Option<u32>,
    offset: i32,
    soffset: Option<ValueId>,
    n: u8,
) -> Result<(), V2Error> {
    let vs = VSharp::read(cx, bits, dword3)?;
    let mut chain = template.after;
    let mut effects = Vec::with_capacity(usize::from(n));
    for k in 0..n {
        let (byte, guard) = vs.scalar_dword(cx, offset, soffset, k);
        let mut a = template.clone();
        a.after = chain;
        a.result = Some(Ty::U32);
        a.guard = Some(guard);
        a.address = Address::Offset {
            index: None,
            offset: Some(byte),
            soffset: None,
            constant: 0,
        };
        chain = cx.fill_effect(Op::Mem(Box::new(a)))?;
        effects.push(chain);
    }
    elide_all(cx, f, usize::from(n))?;
    match effects.as_slice() {
        [one] => fill_result(cx, f, Ty::U32, Op::Loaded(*one)),
        _ => {
            let parts = effects
                .iter()
                .map(|&e| cx.push(Ty::U32, Op::Loaded(e)))
                .collect();
            fill_result(cx, f, Ty::V(Scalar::U32, n), Op::Compose(parts))
        }
    }
}

/// A PC-relative `s_load`: a constant address folds to the table words; a dynamic one reads `MemSpace::CodeConst`.
#[allow(clippy::too_many_arguments)]
fn code_load(
    cx: &mut SiteCx<'_>,
    f: &Facts,
    a: MemAccess,
    at: CodeAddress,
    table: Option<&CodeConsts>,
    offset: i32,
    soffset: Option<ValueId>,
    n: u8,
) -> Result<(), V2Error> {
    let table = table.ok_or_else(|| cx.refuse(Phase::Lift, "PC-relative load without a code table"))?;
    let result = vec_ty(Scalar::U32, n);
    match code_offset(cx, at, table, offset, soffset)? {
        CodeOffset::Constant(rel) => {
            if rel & !3 < 0 {
                return Err(cx.refuse(Phase::Lift, "constant PC-relative load inside the instruction stream"));
            }
            let first = ((rel & !3) / 4) as usize;
            let words = table
                .words
                .get(first..first + usize::from(n))
                .ok_or_else(|| cx.refuse(Phase::Lift, "constant PC-relative load past the code image"))?
                .to_vec();
            elide_all(cx, f, 0)?;
            let op = match words[..] {
                [w] => Op::Bits(u64::from(w)),
                _ => Op::Compose(words.iter().map(|&w| cx.konst(Ty::U32, u64::from(w))).collect()),
            };
            fill_result(cx, f, result, op)
        }
        CodeOffset::Dynamic { x, constant } => {
            let eff = code_words(cx, a, x, constant, n)?;
            elide_all(cx, f, 1)?;
            fill_result(cx, f, result, Op::Loaded(eff))
        }
    }
}

/// Where a dynamic code term is built: at the site, or right after its source on a phi arm's path.
#[derive(Clone, Copy)]
enum Place {
    Site,
    Arm,
}

/// The `U32` byte term of `t`; a phi term is a phi at its block head whose non-PC arms are entry-placed refusals.
/// On a phi arm a first-lane read follows its original read, which its lane operand dominates.
fn code_term(cx: &mut SiteCx<'_>, t: &CodeTerm, at: Place) -> ValueId {
    match t {
        CodeTerm::Dword((v, k)) => dword(cx, *v, *k, at),
        CodeTerm::FirstLane { term, read, lane } => {
            let x = code_term(cx, term, at);
            let op = Op::Lane(LaneOp::Read, Args::new(&[x, *lane]));
            match at {
                Place::Site => cx.push(Ty::U32, op),
                Place::Arm => cx.push_after(*read, Ty::U32, op),
            }
        }
        CodeTerm::Phi { block, arms } => {
            let arms = arms
                .iter()
                .map(|(edge, arm)| {
                    let x = match arm {
                        CodeArm::Pc { delta, term: Some(t) } => {
                            let x = code_term(cx, t, Place::Arm);
                            if *delta == 0 {
                                x
                            } else {
                                let k = cx.push_at_head(BlockId(0), Ty::U32, Op::Bits(u64::from(*delta)));
                                cx.push_after(x, Ty::U32, Op::Int(IntOp::Add, Args::new(&[x, k])))
                            }
                        }
                        CodeArm::Pc { delta, term: None } => {
                            cx.push_at_head(BlockId(0), Ty::U32, Op::Bits(u64::from(*delta)))
                        }
                        CodeArm::Data => cx.push_at_head(BlockId(0), Ty::U32, Op::Refused(PC_ARM_AS_DATA)),
                    };
                    (*edge, x)
                })
                .collect();
            cx.push_at_head(*block, Ty::U32, Op::Phi(arms))
        }
    }
}

/// Dword `k` of `v` as a `U32`.
fn dword(cx: &mut SiteCx<'_>, v: ValueId, k: u8, at: Place) -> ValueId {
    let ty = cx.ty(v);
    if k == 0 && ty == Ty::U32 {
        return v;
    }
    let put = |cx: &mut SiteCx<'_>, anchor: ValueId, ty: Ty, op: Op| match at {
        Place::Site => cx.push(ty, op),
        Place::Arm => cx.push_after(anchor, ty, op),
    };
    let n = (ty.bits().unwrap_or(32) / 32) as u8;
    let lanes = if ty == Ty::V(Scalar::U32, n) {
        v
    } else {
        put(cx, v, Ty::V(Scalar::U32, n), Op::Bitcast(v))
    };
    put(cx, lanes, Ty::U32, Op::Extract { value: lanes, index: k })
}
