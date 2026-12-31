//! Descriptor binding resolution and value-numbering keys for GVN.
use super::super::super::ir::{
    Args, DescKind, DescWord, DescriptorArm, ExecMask, FpMode, Fx, MaskOp, Module, Op, ResourceProvenance, Ty, Value,
    ValueId,
};
use super::super::Forward;
use crate::ResourceType;
use std::hash::{Hash, Hasher};

/// Static descriptor binding identity ignoring `ResourceType` so same-slot SRV/UAV overlap always collides.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum BindingKey {
    Root { slot: u8 },
    Table { slot: u8, index: u64 },
    Heap { index: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DescLeaf {
    Exact { binding: BindingKey, kind: ResourceType },
    Dynamic { kind: ResourceType },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RoDesc {
    Static(BindingKey),
    Dynamic,
}

pub(super) const DESC_WALK_DEPTH: usize = 16;

/// Walks a descriptor value through phis/selects/bitcasts; returns `false` if any path is unknown, pending or cyclic.
pub(super) fn collect_desc_leaves(
    m: &Module,
    fwd: Option<&Forward>,
    id: ValueId,
    depth: usize,
    seen: &mut Vec<ValueId>,
    out: &mut Vec<DescLeaf>,
) -> bool {
    let id = fwd.map_or(id, |f| f.get(id));
    if depth == 0 || seen.contains(&id) {
        return false;
    }
    let Some(v) = m.values.get(id.index()) else {
        return false;
    };
    seen.push(id);
    let const_idx = |x: ValueId| -> Option<u64> {
        let x = fwd.map_or(x, |f| f.get(x));
        let iv = m.values.get(x.index())?;
        match (&iv.op, iv.guard) {
            (Op::Bits(k), None) => Some(*k),
            _ => None,
        }
    };
    let ok = match &v.op {
        Op::Descriptor(prov) => match *prov {
            ResourceProvenance::Root { slot, kind } => {
                out.push(DescLeaf::Exact { binding: BindingKey::Root { slot }, kind });
                true
            }
            ResourceProvenance::Table { slot, index, kind, .. } => {
                match const_idx(index) {
                    Some(k) => out.push(DescLeaf::Exact { binding: BindingKey::Table { slot, index: k }, kind }),
                    None => out.push(DescLeaf::Dynamic { kind }),
                }
                true
            }
            ResourceProvenance::Heap { index, kind } => {
                match const_idx(index) {
                    Some(k) => out.push(DescLeaf::Exact { binding: BindingKey::Heap { index: k }, kind }),
                    None => out.push(DescLeaf::Dynamic { kind }),
                }
                true
            }
            ResourceProvenance::ImmediateSampler(_) => false,
        },
        Op::DescriptorPhi(arms) => {
            let mut any_live = false;
            let mut all_ok = true;
            for (_, arm) in arms {
                match arm {
                    DescriptorArm::Dead(_) => {}
                    DescriptorArm::Pending(_) => all_ok = false,
                    DescriptorArm::Bound(a) => {
                        any_live = true;
                        if !collect_desc_leaves(m, fwd, *a, depth - 1, seen, out) {
                            all_ok = false;
                        }
                    }
                }
            }
            any_live && all_ok
        }
        Op::Select { yes, no, .. } => {
            let a = collect_desc_leaves(m, fwd, *yes, depth - 1, seen, out);
            let b = collect_desc_leaves(m, fwd, *no, depth - 1, seen, out);
            a && b
        }
        Op::Phi(arms) => {
            let mut all_ok = !arms.is_empty();
            for &(_, a) in arms {
                if !collect_desc_leaves(m, fwd, a, depth - 1, seen, out) {
                    all_ok = false;
                }
            }
            all_ok
        }
        Op::Bitcast(a) => collect_desc_leaves(m, fwd, *a, depth - 1, seen, out),
        _ => false,
    };
    seen.pop();
    ok
}

/// Resolves a buffer descriptor if and only if every reachable arm is a single read-only CBV/SRV (no mixed phi arms).
pub(super) fn resolve_ro_buffer_desc(m: &Module, fwd: Option<&Forward>, id: ValueId) -> Option<RoDesc> {
    let id = fwd.map_or(id, |f| f.get(id));
    let v = m.values.get(id.index())?;
    if !matches!(v.ty, Ty::Desc(DescKind::Buffer | DescKind::TypedBuffer)) {
        return None;
    }
    let is_ro = |k: ResourceType| matches!(k, ResourceType::Cbv | ResourceType::Srv);
    if let Op::Descriptor(prov) = &v.op {
        let const_idx = |x: ValueId| -> Option<u64> {
            let x = fwd.map_or(x, |f| f.get(x));
            let iv = m.values.get(x.index())?;
            match (&iv.op, iv.guard) {
                (Op::Bits(k), None) => Some(*k),
                _ => None,
            }
        };
        return match *prov {
            ResourceProvenance::Root { slot, kind } => is_ro(kind).then_some(RoDesc::Static(BindingKey::Root { slot })),
            ResourceProvenance::Table { slot, index, kind, .. } if is_ro(kind) => Some(match const_idx(index) {
                Some(k) => RoDesc::Static(BindingKey::Table { slot, index: k }),
                None => RoDesc::Dynamic,
            }),
            ResourceProvenance::Heap { index, kind } if is_ro(kind) => Some(match const_idx(index) {
                Some(k) => RoDesc::Static(BindingKey::Heap { index: k }),
                None => RoDesc::Dynamic,
            }),
            _ => None,
        };
    }
    let mut seen = Vec::new();
    let mut leaves = Vec::new();
    if !collect_desc_leaves(m, fwd, id, DESC_WALK_DEPTH, &mut seen, &mut leaves) || leaves.is_empty() {
        return None;
    }
    match leaves[0] {
        DescLeaf::Exact { binding, kind } if is_ro(kind) => {
            let uniform = leaves[1..].iter().all(|l| matches!(*l, DescLeaf::Exact { binding: b, kind: k } if b == binding && is_ro(k)));
            uniform.then_some(RoDesc::Static(binding))
        }
        DescLeaf::Dynamic { kind } if is_ro(kind) && leaves.len() == 1 => Some(RoDesc::Dynamic),
        _ => None,
    }
}

/// A provenance index's value number: its forwarded value, or the constant it holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::v2::opt) enum IndexVn {
    Value(ValueId),
    Const(Ty, u64),
}

fn index_vn(m: &Module, fwd: Option<&Forward>, x: ValueId) -> IndexVn {
    let x = fwd.map_or(x, |f| f.get(x));
    let v = &m.values[x.index()];
    match (&v.op, v.guard) {
        (Op::Bits(k), None) => IndexVn::Const(v.ty, *k),
        _ => IndexVn::Value(x),
    }
}

/// A descriptor's identity: provenance with its index value-numbered (descriptor tables and heaps are host-immutable).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::v2::opt) enum DescVn {
    Root { slot: u8, kind: crate::ResourceType },
    Immediate([u32; 4]),
    Table { slot: u8, kind: crate::ResourceType, bounds: super::super::super::ir::TableBounds, index: IndexVn },
    Heap { kind: crate::ResourceType, index: IndexVn },
}

pub(in crate::v2::opt) fn desc_vn(m: &Module, fwd: Option<&Forward>, src: &ResourceProvenance) -> DescVn {
    match *src {
        ResourceProvenance::Root { slot, kind } => DescVn::Root { slot, kind },
        ResourceProvenance::ImmediateSampler(words) => DescVn::Immediate(words),
        ResourceProvenance::Table { slot, index, kind, bounds } => {
            DescVn::Table { slot, kind, bounds, index: index_vn(m, fwd, index) }
        }
        ResourceProvenance::Heap { index, kind } => DescVn::Heap { kind, index: index_vn(m, fwd, index) },
    }
}

#[inline(always)]
fn pack_header(tag: u8, ty: Ty, guard: Option<ExecMask>) -> u64 {
    let ty_bits: u64 = match ty {
        Ty::Mask => 0,
        Ty::S(s) => 1 | ((s as u64) << 2),
        Ty::V(s, n) => 2 | ((s as u64) << 2) | (u64::from(n) << 6),
        Ty::Effect | Ty::Desc(_) => 3,
    };
    let guard_bits: u64 = match guard {
        None => 0,
        Some(g) => (1u64 << 24) | (u64::from(g.0.0) << 32),
    };
    u64::from(tag) | (ty_bits << 8) | guard_bits
}

#[inline(always)]
fn pack_fp_mode(m: &FpMode) -> u64 {
    let FpMode {
        precision,
        rounding,
        nan,
        flush_input,
        flush_output,
        absolute,
        negate,
        negate_hi,
        scale,
        clamp,
        legacy,
        ieee,
        dx10_clamp,
    } = *m;
    (precision as u64)
        | ((rounding as u64) << 2)
        | ((nan as u64) << 4)
        | ((scale as u64) << 5)
        | (u64::from(flush_input) << 7)
        | (u64::from(flush_output) << 8)
        | (u64::from(clamp) << 9)
        | (u64::from(legacy) << 10)
        | (u64::from(ieee) << 11)
        | (u64::from(dx10_clamp) << 12)
        | (u64::from(absolute[0]) << 13)
        | (u64::from(absolute[1]) << 14)
        | (u64::from(absolute[2]) << 15)
        | (u64::from(negate[0]) << 16)
        | (u64::from(negate[1]) << 17)
        | (u64::from(negate[2]) << 18)
        | (u64::from(negate_hi[0]) << 19)
        | (u64::from(negate_hi[1]) << 20)
        | (u64::from(negate_hi[2]) << 21)
}

#[inline(always)]
fn hash_args(h: &mut Fx, args: &Args) {
    match args.as_slice() {
        [] => {}
        [a] => h.write_u64(u64::from(a.0) | (1u64 << 32)),
        [a, b] => h.write_u64(u64::from(a.0) | (u64::from(b.0) << 32)),
        [a, b, c] => {
            h.write_u64(u64::from(a.0) | (u64::from(b.0) << 32));
            h.write_u64(u64::from(c.0) | (3u64 << 32));
        }
        rest => {
            for &x in rest {
                h.write_u32(x.0);
            }
        }
    }
}

/// Fx hash of `(payload, ty, guard, operands)`, confirmed by `same_value`. Pure, EXEC-independent values only: never effects, descriptors, collectives, derivatives or helper-sensitive ops.
#[inline]
pub(super) fn key(v: &Value) -> Option<u64> {
    if matches!(v.ty, Ty::Effect | Ty::Desc(_)) {
        return None;
    }
    let mut h = Fx::default();
    match &v.op {
        Op::Bits(k) => {
            h.write_u64(pack_header(1, v.ty, v.guard));
            h.write_u64(*k);
        }
        Op::Input(i) => {
            h.write_u64(pack_header(2, v.ty, v.guard));
            i.hash(&mut h);
        }
        Op::Sys(s) => {
            h.write_u64(pack_header(3, v.ty, v.guard));
            s.hash(&mut h);
        }
        Op::Extract { value, index } => {
            h.write_u64(pack_header(4, v.ty, v.guard));
            h.write_u64(u64::from(value.0) | (u64::from(*index) << 32));
        }
        Op::Select { condition, yes, no } => {
            h.write_u64(pack_header(5, v.ty, v.guard));
            h.write_u64(u64::from(condition.0) | (u64::from(yes.0) << 32));
            h.write_u64(u64::from(no.0));
        }
        Op::Compose(parts) => {
            h.write_u64(pack_header(6, v.ty, v.guard));
            h.write_u64(parts.len() as u64);
            let mut chunks = parts.chunks_exact(2);
            for c in &mut chunks {
                h.write_u64(u64::from(c[0].0) | (u64::from(c[1].0) << 32));
            }
            if let [last] = chunks.remainder() {
                h.write_u64(u64::from(last.0));
            }
        }
        Op::Bitcast(a) => {
            h.write_u64(pack_header(7, v.ty, v.guard));
            h.write_u64(u64::from(a.0));
        }
        Op::Int(o, args) => {
            h.write_u64(pack_header(8, v.ty, v.guard));
            o.hash(&mut h);
            hash_args(&mut h, args);
        }
        Op::Fp(o, args, mode) => {
            h.write_u64(pack_header(9, v.ty, v.guard));
            o.hash(&mut h);
            h.write_u64(pack_fp_mode(mode));
            hash_args(&mut h, args);
        }
        Op::Cvt(o, args, mode) => {
            h.write_u64(pack_header(10, v.ty, v.guard));
            o.hash(&mut h);
            h.write_u64(pack_fp_mode(mode));
            hash_args(&mut h, args);
        }
        Op::Mask(o, args) if !matches!(o, MaskOp::Ballot | MaskOp::Helpers) => {
            h.write_u64(pack_header(11, v.ty, v.guard));
            o.hash(&mut h);
            hash_args(&mut h, args);
        }
        Op::DescWord { desc, word } => {
            h.write_u64(pack_header(12, v.ty, v.guard));
            let w: u64 = match *word {
                DescWord::Image(k) => 1 | (u64::from(k) << 8),
                DescWord::BufferAddress(k) => 2 | (u64::from(k) << 8),
                DescWord::BufferRecords => 3,
            };
            h.write_u64(u64::from(desc.0) | (w << 32));
        }
        _ => return None,
    }
    Some(h.finish())
}

/// Two keyed values are interchangeable: same type, guard and op (payload and operands included).
#[inline(always)]
pub(super) fn same_value(m: &Module, a: ValueId, b: ValueId) -> bool {
    let (va, vb) = (&m.values[a.index()], &m.values[b.index()]);
    va.ty == vb.ty && va.guard == vb.guard && va.op == vb.op
}
