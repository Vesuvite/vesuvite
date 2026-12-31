//! C: MIMG accesses.
use super::super::contracts::{Phase, V2Error};
use super::super::ir::{
    Address, Args, AtomicOp, ImageDim, ImageOp, ImageShape, LodMode, MemOp, MemSpace, Op,
    SampleKind, Scalar, Ty, ValueId,
};
use super::super::lift_cfg::SiteCx;
use super::provenance::{Fetched, Plan, materialize};
use super::{Facts, access, cache_flags, fill_result, role, vec_ty};
use crate::gfx10::Fields;

/// The descriptor shape of a MIMG `dim` field.
pub(super) fn shape(dim: u8) -> ImageShape {
    let (dim, arrayed, msaa) = match dim & 7 {
        0 => (ImageDim::D1, false, false),
        1 => (ImageDim::D2, false, false),
        2 => (ImageDim::D3, false, false),
        3 => (ImageDim::Cube, false, false),
        4 => (ImageDim::D1, true, false),
        5 => (ImageDim::D2, true, false),
        6 => (ImageDim::D2, false, true),
        _ => (ImageDim::D2, true, true),
    };
    ImageShape { dim, arrayed, msaa }
}

/// (coordinates, derivatives per direction) of a `dim` field.
fn coords(dim: u8) -> (u8, u8) {
    [
        (1, 1),
        (2, 2),
        (3, 3),
        (3, 2),
        (2, 1),
        (3, 2),
        (3, 2),
        (4, 2),
    ][usize::from(dim & 7)]
}

/// What a MIMG mnemonic does and which address parts it takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Parts {
    pub op: ImageOp,
    pub offset: bool,
    pub bias: bool,
    pub compare: bool,
    pub grad: bool,
    /// LOD, min-LOD clamp or mip level after the coordinates.
    pub trailing: bool,
    pub float_coords: bool,
}

pub(super) fn parts(name: &str) -> Option<Parts> {
    let sampled = name
        .strip_prefix("image_sample")
        .map(|rest| (rest, false))
        .or_else(|| name.strip_prefix("image_gather4").map(|rest| (rest, true)));
    if let Some((rest, gather)) = sampled {
        let (mut c, mut o, mut b, mut l, mut lz, mut d, mut cl) =
            (false, false, false, false, false, false, false);
        for t in rest.split('_').filter(|t| !t.is_empty()) {
            match t {
                "c" => c = true,
                "o" => o = true,
                "b" => b = true,
                "l" => l = true,
                "lz" => lz = true,
                "d" => d = true,
                "cl" => cl = true,
                _ => return None,
            }
        }
        if l && cl {
            return None;
        }
        let lod = if lz {
            LodMode::Zero
        } else if l {
            LodMode::Lod
        } else if b {
            LodMode::Bias
        } else if d {
            LodMode::Grad
        } else {
            LodMode::Implicit
        };
        let kind = if c {
            SampleKind::Compare
        } else {
            SampleKind::Plain
        };
        let op = if gather {
            ImageOp::Gather4 { kind, lod, clamp: cl }
        } else {
            ImageOp::Sample { kind, lod, clamp: cl }
        };
        return Some(Parts {
            op,
            offset: o,
            bias: b,
            compare: c,
            grad: d,
            trailing: l || cl,
            float_coords: true,
        });
    }
    let plain = |op, trailing| Parts {
        op,
        offset: false,
        bias: false,
        compare: false,
        grad: false,
        trailing,
        float_coords: false,
    };
    Some(match name {
        "image_load" => plain(ImageOp::Load { mip: false }, false),
        "image_load_mip" => plain(ImageOp::Load { mip: true }, true),
        "image_store" => plain(ImageOp::Store { mip: false }, false),
        "image_store_mip" => plain(ImageOp::Store { mip: true }, true),
        "image_get_resinfo" => plain(ImageOp::GetResinfo, false),
        "image_get_lod" => Parts {
            float_coords: true,
            ..plain(ImageOp::GetLod, false)
        },
        n if n.starts_with("image_atomic_") => plain(ImageOp::Load { mip: false }, false),
        _ => return None,
    })
}

fn image_atomic(name: &str) -> Option<AtomicOp> {
    Some(match name.strip_prefix("image_atomic_")? {
        "swap" => AtomicOp::Swap,
        "cmpswap" => AtomicOp::CmpSwap,
        "add" => AtomicOp::Add,
        "sub" => AtomicOp::Sub,
        "smin" => AtomicOp::SMin,
        "umin" => AtomicOp::UMin,
        "smax" => AtomicOp::SMax,
        "umax" => AtomicOp::UMax,
        "and" => AtomicOp::And,
        "or" => AtomicOp::Or,
        "xor" => AtomicOp::Xor,
        "inc" => AtomicOp::Inc,
        "dec" => AtomicOp::Dec,
        _ => return None,
    })
}

/// The address dwords, in order, from one range or from NSA registers.
pub(super) fn address_dwords(
    cx: &mut SiteCx<'_>,
    addr: &[crate::gfx10::Operand],
) -> Result<Vec<ValueId>, V2Error> {
    if let [one] = addr {
        let n = super::dwords(*one);
        let whole = cx.read(role::addr(0), vec_ty(Scalar::U32, n))?;
        if n == 1 {
            return Ok(vec![whole]);
        }
        return Ok((0..n)
            .map(|k| {
                cx.push(
                    Ty::U32,
                    Op::Extract {
                        value: whole,
                        index: k,
                    },
                )
            })
            .collect());
    }
    (0..addr.len())
        .map(|i| cx.read(role::addr(i as u8), Ty::U32))
        .collect()
}

/// Consumes address dwords: whole 32-bit items, or 16-bit halves packed in pairs.
struct Cursor {
    dwords: Vec<ValueId>,
    at: usize,
}

impl Cursor {
    fn dword(&mut self, cx: &SiteCx<'_>) -> Result<ValueId, V2Error> {
        let d = *self
            .dwords
            .get(self.at)
            .ok_or_else(|| cx.refuse(Phase::Lift, "image address shorter than its operation"))?;
        self.at += 1;
        Ok(d)
    }

    /// `n` values of type `s` (32-bit each, or packed halves when `s` is 16-bit).
    fn take(&mut self, cx: &mut SiteCx<'_>, n: u8, s: Scalar) -> Result<Vec<ValueId>, V2Error> {
        let mut out = Vec::with_capacity(usize::from(n));
        if s.bits() == 32 {
            for _ in 0..n {
                let d = self.dword(cx)?;
                out.push(if s == Scalar::U32 {
                    d
                } else {
                    cx.push(Ty::S(s), Op::Bitcast(d))
                });
            }
            return Ok(out);
        }
        for pair in 0..n.div_ceil(2) {
            let d = self.dword(cx)?;
            let halves = cx.push(Ty::V(s, 2), Op::Bitcast(d));
            for k in 0..2u8 {
                if 2 * pair + k < n {
                    out.push(cx.push(
                        Ty::S(s),
                        Op::Extract {
                            value: halves,
                            index: k,
                        },
                    ));
                }
            }
        }
        Ok(out)
    }
}

/// MIMG sample, gather, load, store, atomics and queries.
pub(super) fn lift(
    cx: &mut SiteCx<'_>,
    f: &Facts,
    plan: &Plan,
    fetched: &Fetched,
) -> Result<(), V2Error> {
    let name = f.name();
    let Fields::Image {
        data,
        addr,
        dmask,
        dim,
        unorm,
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
    let (data, dmask, dim, unorm, a16, d16, tfe, lwe, cache) =
        (*data, *dmask, *dim, *unorm, *a16, *d16, *tfe, *lwe, *cache);
    let p = parts(name).ok_or_else(|| cx.refuse(Phase::Lift, "unsupported image operation"))?;
    let atomic = image_atomic(name);
    if name.starts_with("image_atomic_") && atomic.is_none() {
        return Err(cx.refuse(Phase::Lift, "unsupported image atomic"));
    }
    let mut cur = Cursor {
        dwords: address_dwords(cx, addr)?,
        at: 0,
    };
    let (half_f, half_u) = if a16 {
        (Scalar::F16, Scalar::U16)
    } else {
        (Scalar::F32, Scalar::U32)
    };
    let coord_s = if p.float_coords { half_f } else { half_u };
    let offset = if p.offset { Some(cur.dword(cx)?) } else { None };
    let bias = if p.bias {
        let d = cur.dword(cx)?;
        Some(if a16 {
            let h = cx.push(Ty::F16X2, Op::Bitcast(d));
            cx.push(Ty::F16, Op::Extract { value: h, index: 0 })
        } else {
            cx.push(Ty::F32, Op::Bitcast(d))
        })
    } else {
        None
    };
    let compare = if p.compare {
        let d = cur.dword(cx)?;
        Some(cx.push(Ty::F32, Op::Bitcast(d)))
    } else {
        None
    };
    let (n_coords, n_grads) = coords(dim);
    let mut gradients = Vec::new();
    if p.grad {
        for _ in 0..2 {
            gradients.extend(cur.take(cx, n_grads, half_f)?);
        }
    }
    let (coords, lod) = match p.op {
        ImageOp::GetResinfo => (Vec::new(), Some(cur.take(cx, 1, Scalar::U32)?[0])),
        _ => {
            let total = n_coords + u8::from(p.trailing);
            let mut values = if a16 {
                cur.take(cx, total, coord_s)?
            } else {
                let mut v = cur.take(cx, n_coords, coord_s)?;
                if p.trailing {
                    let s = if p.float_coords {
                        Scalar::F32
                    } else {
                        Scalar::U32
                    };
                    v.extend(cur.take(cx, 1, s)?);
                }
                v
            };
            let lod = p.trailing.then(|| values.pop()).flatten();
            (values, lod)
        }
    };
    if cur.at != cur.dwords.len() {
        return Err(cx.refuse(Phase::Lift, "image address longer than its operation"));
    }
    let gather = matches!(p.op, ImageOp::Gather4 { .. });
    let channels = if gather {
        4
    } else {
        (dmask.count_ones() as u8).max(1)
    };
    let data_dwords = if d16 { channels.div_ceil(2) } else { channels };
    let element = match (p.op, d16) {
        (ImageOp::Sample { .. } | ImageOp::Gather4 { .. } | ImageOp::GetLod, false) => Scalar::F32,
        (ImageOp::Sample { .. } | ImageOp::Gather4 { .. } | ImageOp::GetLod, true) => Scalar::F16,
        (_, true) => Scalar::U16,
        _ => Scalar::U32,
    };
    let status = tfe || lwe;
    let result_ty = if status {
        Ty::V(Scalar::U32, data_dwords + 1)
    } else {
        vec_ty(element, channels)
    };
    let op = match (atomic, p.op) {
        (Some(op), _) => MemOp::Atomic {
            op,
            returns: cache.glc,
        },
        (None, op) => MemOp::Image(op),
    };
    let writes = matches!(
        op,
        MemOp::Atomic { .. } | MemOp::Image(ImageOp::Store { .. })
    );
    // A 64-bit image atomic's dmask selects two dwords per operand (R64UI views).
    let word = match op {
        MemOp::Atomic { op: AtomicOp::CmpSwap, .. } if channels == 4 => Scalar::U64,
        MemOp::Atomic { op: AtomicOp::CmpSwap, .. } => Scalar::U32,
        MemOp::Atomic { .. } if channels == 2 => Scalar::U64,
        _ => Scalar::U32,
    };
    let data_args: Vec<ValueId> = match op {
        MemOp::Atomic {
            op: AtomicOp::CmpSwap,
            ..
        } => {
            let pair = cx.read(role::DATA, Ty::V(word, 2))?;
            (0..2u8)
                .map(|k| {
                    cx.push(
                        Ty::S(word),
                        Op::Extract {
                            value: pair,
                            index: k,
                        },
                    )
                })
                .collect()
        }
        MemOp::Atomic { .. } => vec![cx.read(role::DATA, Ty::S(word))?],
        MemOp::Image(ImageOp::Store { .. }) => {
            vec![cx.read(role::DATA, vec_ty(Scalar::U32, data_dwords))?]
        }
        _ => Vec::new(),
    };
    let _ = data;
    let &(ref origin, use_) = plan
        .origin(f.site, role::BASE)
        .ok_or_else(|| cx.refuse(Phase::Lift, "image resource not traced"))?;
    if use_.writes != writes {
        return Err(cx.refuse(Phase::Lift, "image access role disagrees with its plan"));
    }
    let descriptor = materialize(cx, origin, use_, plan.fetches(), fetched, false)?;
    let sampler = match plan.origin(f.site, role::SAMPLER) {
        Some((o, u)) => Some(materialize(cx, o, *u, plan.fetches(), fetched, false)?),
        None => None,
    };
    let after = f
        .after
        .ok_or_else(|| cx.refuse(Phase::Lift, "image access without an effect slot"))?;
    let mut a = access(after, op, MemSpace::Image, cx.exec());
    a.descriptor = Some(descriptor);
    a.sampler = sampler;
    a.address = Address::Image {
        coords,
        offset,
        bias,
        compare,
        lod,
        gradients,
    };
    a.data = Args::new(&data_args);
    a.dmask = dmask;
    a.flags = cache_flags(cache);
    a.flags.unorm = unorm;
    a.flags.a16 = a16;
    a.flags.d16 = d16;
    a.flags.tfe = tfe;
    a.flags.lwe = lwe;
    let returns = match op {
        MemOp::Atomic { returns, .. } => returns,
        MemOp::Image(ImageOp::Store { .. }) => false,
        _ => true,
    };
    a.result = returns.then_some(match op {
        MemOp::Atomic { .. } => Ty::S(word),
        _ => result_ty,
    });
    let result = a.result;
    let eff = cx.fill_effect(Op::Mem(Box::new(a)))?;
    for _ in 1..f.effects {
        cx.elide_effect()?;
    }
    match result {
        Some(ty) if !f.defs.is_empty() => fill_result(cx, f, ty, Op::Loaded(eff)),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_corpus_mimg_mnemonic_parses() {
        for name in [
            "image_sample",
            "image_sample_lz",
            "image_sample_l",
            "image_sample_b",
            "image_sample_d",
            "image_sample_d_cl",
            "image_sample_c_lz",
            "image_gather4",
            "image_gather4_lz",
            "image_gather4_l",
            "image_gather4_l_o",
            "image_gather4_lz_o",
            "image_load",
            "image_load_mip",
            "image_store",
            "image_atomic_umax",
            "image_atomic_umin",
            "image_atomic_or",
            "image_atomic_add",
            "image_atomic_cmpswap",
            "image_get_resinfo",
            "image_get_lod",
        ] {
            assert!(parts(name).is_some(), "{name}");
        }
        let d_cl = parts("image_sample_d_cl").unwrap();
        assert_eq!(
            d_cl.op,
            ImageOp::Sample {
                kind: SampleKind::Plain,
                lod: LodMode::Grad,
                clamp: true
            }
        );
        assert!(d_cl.grad && d_cl.trailing);
        let g = parts("image_gather4_lz_o").unwrap();
        assert!(g.offset && !g.trailing);
        assert_eq!(
            image_atomic("image_atomic_cmpswap"),
            Some(AtomicOp::CmpSwap)
        );
        assert!(parts("image_load_pck").is_none());
    }

    #[test]
    fn dims_map_to_shapes() {
        assert_eq!(shape(3).dim, ImageDim::Cube);
        assert!(shape(5).arrayed && !shape(5).msaa);
        assert!(shape(7).arrayed && shape(7).msaa);
        assert_eq!(coords(5), (3, 2));
    }
}
