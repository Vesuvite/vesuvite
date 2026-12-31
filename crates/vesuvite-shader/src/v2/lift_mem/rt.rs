//! C: BVH intersection (`image_bvh_intersect_ray`, `image_bvh64_intersect_ray`).
use super::super::contracts::{Phase, V2Error};
use super::super::ir::{Address, MemOp, MemSpace, Op, Scalar, Ty, ValueId};
use super::super::lift_cfg::SiteCx;
use super::image::address_dwords;
use super::provenance::{Fetched, Origin, Plan, materialize};
use super::{Facts, access, cache_flags, fill_result, role};
use crate::bvh;
use crate::gfx10::Fields;

/// Address dwords: node pointer (1 or 2), extent, origin xyz, then direction and inverse direction (3 + 3 dwords, or 3 dwords of packed halves with `a16`).
pub(super) fn ray_dwords(wide: bool, a16: bool) -> usize {
    let node = if wide { 2 } else { 1 };
    node + 1 + 3 + if a16 { 3 } else { 6 }
}

/// Whether a constant descriptor dword 3 names a ray-tracing structure that returns barycentrics.
pub(super) fn structure_flags_ok(dword3: u32) -> bool {
    dword3 >> 28 == bvh::DESCRIPTOR_TYPE && dword3 & bvh::RETURN_BARYCENTRICS != 0
}

pub(super) fn lift(
    cx: &mut SiteCx<'_>,
    f: &Facts,
    plan: &Plan,
    fetched: &Fetched,
) -> Result<(), V2Error> {
    let Fields::Image {
        addr,
        dmask,
        r128,
        a16,
        d16,
        tfe,
        lwe,
        cache,
        ..
    } = &f.fields
    else {
        return Err(cx.refuse(Phase::Lift, "image fields expected"));
    };
    let (dmask, r128, a16, d16, tfe, lwe, cache) =
        (*dmask, *r128, *a16, *d16, *tfe, *lwe, *cache);
    let wide = match f.name() {
        "image_bvh_intersect_ray" => false,
        "image_bvh64_intersect_ray" => true,
        _ => return Err(cx.refuse(Phase::Lift, "unsupported ray operation")),
    };
    if !r128 {
        return Err(cx.refuse(Phase::Lift, "ray test without a 128-bit descriptor"));
    }
    if d16 || tfe || lwe || dmask != 0xf {
        return Err(cx.refuse(Phase::Lift, "ray test with result modifiers"));
    }
    let dwords = address_dwords(cx, addr)?;
    if dwords.len() != ray_dwords(wide, a16) {
        return Err(cx.refuse(Phase::Lift, "ray address of the wrong length"));
    }
    let &(ref origin, use_) = plan
        .origin(f.site, role::BASE)
        .ok_or_else(|| cx.refuse(Phase::Lift, "ray structure not traced"))?;
    let after = f
        .after
        .ok_or_else(|| cx.refuse(Phase::Lift, "ray test without an effect slot"))?;
    let mut a = match origin {
        &Origin::RayMemory { dword3 } => {
            if !structure_flags_ok(dword3) {
                return Err(cx.refuse(Phase::Lift, "ray structure descriptor flags"));
            }
            let mut a = access(after, MemOp::Bvh, MemSpace::Global, cx.exec());
            a.address = Address::Ray(memory_ray(cx, dwords)?);
            a
        }
        Origin::Root { .. } => {
            return Err(cx.refuse(
                Phase::Lift,
                "ray structure from a root address: its base counts 256-byte units",
            ));
        }
        origin => {
            let descriptor = materialize(cx, origin, use_, plan.fetches(), fetched, false)?;
            let mut a = access(after, MemOp::Bvh, MemSpace::Image, cx.exec());
            a.descriptor = Some(descriptor);
            a.address = Address::Ray(dwords);
            a
        }
    };
    a.dmask = dmask;
    a.flags = cache_flags(cache);
    a.flags.a16 = a16;
    let ty = Ty::V(Scalar::U32, 4);
    a.result = Some(ty);
    let eff = cx.fill_effect(Op::Mem(Box::new(a)))?;
    for _ in 1..f.effects {
        cx.elide_effect()?;
    }
    fill_result(cx, f, ty, Op::Loaded(eff))
}

/// Descriptor dwords 0 (base) and 1 (base high byte, box sort) ahead of the ray dwords.
fn memory_ray(cx: &mut SiteCx<'_>, ray: Vec<ValueId>) -> Result<Vec<ValueId>, V2Error> {
    let desc = cx.read(role::BASE, Ty::V(Scalar::U32, 4))?;
    let mut parts: Vec<ValueId> = (0..2)
        .map(|index| cx.push(Ty::U32, Op::Extract { value: desc, index }))
        .collect();
    parts.extend(ray);
    Ok(parts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ray_address_lengths_match_the_decoder() {
        assert_eq!(ray_dwords(false, false), 11);
        assert_eq!(ray_dwords(true, false), 12);
        assert_eq!(ray_dwords(false, true), 8);
        assert_eq!(ray_dwords(true, true), 9);
    }

    #[test]
    fn structure_flags_use_bvh_constants() {
        let ok = bvh::DESCRIPTOR_TYPE << 28 | bvh::RETURN_BARYCENTRICS;
        assert!(structure_flags_ok(ok));
        assert!(!structure_flags_ok(bvh::DESCRIPTOR_TYPE << 28));
        assert!(!structure_flags_ok(bvh::RETURN_BARYCENTRICS));
    }
}
