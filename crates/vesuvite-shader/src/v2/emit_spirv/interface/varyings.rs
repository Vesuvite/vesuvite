use super::super::types::{TypeKey, cap, dec, glsl, op, storage};
use super::super::{Ctx, R, refuse_at};
use super::{
    CAP_FRAGMENT_BARYCENTRIC_KHR, DEC_COMPONENT, DEC_PER_VERTEX_KHR, EXT_BARYCENTRIC,
    GLSL_PACK_HALF_2X16, GLSL_UNPACK_HALF_2X16, bary_builtin, perspective,
};
use crate::HwStage;
use crate::v2::ir::{BaryKind, Interp, IoComp, IoSlot, Ty};

/// How one PS attribute location is declared, fixed from every live read before the walk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AttrKind {
    Flat,
    Smooth(BaryKind),
    /// `PerVertexKHR` array: hardware P0, P10 and P20 from the three vertices.
    PerVertex,
}

/// The 32-bit SPIR-V element type an interface variable carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Carrier {
    F32,
    U32,
    I32,
}

impl Carrier {
    /// A render target or vertex input: each channel a whole value of the element's signedness.
    pub(super) fn target(comp: Option<IoComp>) -> Self {
        match comp {
            None | Some(IoComp::F32 | IoComp::F16) => Self::F32,
            Some(IoComp::I32 | IoComp::I16) => Self::I32,
            Some(IoComp::U32 | IoComp::U16) => Self::U32,
        }
    }

    /// A varying: 16-bit elements keep their packed dwords, float halves in `f32`, integer halves in `u32`.
    pub(super) fn varying(comp: Option<IoComp>) -> Self {
        match comp {
            Some(IoComp::U16 | IoComp::I16) => Self::U32,
            c => Self::target(c),
        }
    }
}

/// One varying variable: a signature element's channels at its `Location` and `Component`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Decl {
    pub(super) location: u32,
    pub(super) component: u8,
    pub(super) comps: u8,
    pub(super) carrier: Carrier,
}

/// The variable carrying channel `chan` of a varying row (an unlisted row is one `vec4`, 16-bit elements share one packed row).
pub(super) fn varying_decl(slots: &[IoSlot], location: u32, per_primitive: bool, chan: u8) -> Result<Option<Decl>, &'static str> {
    let row: Vec<&IoSlot> =
        slots.iter().filter(|s| s.location == location && s.per_primitive == per_primitive).collect();
    let whole = |comp| Decl { location, component: 0, comps: 4, carrier: Carrier::varying(comp) };
    let Some(first) = row.first() else {
        return Ok(Some(whole(None)));
    };
    let mut taken = 0u8;
    for s in &row {
        let mask = ((1u16 << s.comps) - 1) << s.component;
        if s.comps == 0 || mask > 0xf || taken & mask as u8 != 0 {
            return Err("overlapping signature elements");
        }
        taken |= mask as u8;
    }
    let half = |s: &IoSlot| s.comp.is_some_and(IoComp::half);
    if row.iter().any(|s| half(s)) {
        if !row.iter().all(|s| half(s)) {
            return Err("16-bit signature element sharing its row");
        }
        let carrier = Carrier::varying(first.comp);
        if row.iter().any(|s| Carrier::varying(s.comp) != carrier) {
            return Err("16-bit signature elements of different carriers sharing a row");
        }
        return Ok(Some(whole(first.comp)));
    }
    Ok(row
        .iter()
        .find(|s| (s.component..s.component + s.comps).contains(&chan))
        .map(|s| Decl { location, component: s.component, comps: s.comps, carrier: Carrier::varying(s.comp) }))
}

/// One declaration serves every read of a location: flat, one smooth kind, else per vertex (evaluated in-shader).
pub(super) fn attr_kind(reads: &[(Interp, usize)]) -> R<AttrKind> {
    let pull = Interp::Bary(BaryKind::PerspPullModel);
    if let Some(&(_, at)) = reads.iter().find(|&&(i, _)| i == pull) {
        return Err(refuse_at(at, "pull-model interpolation"));
    }
    let all = |want: Interp| reads.iter().all(|&(i, _)| i == want);
    Ok(match reads.first().map(|&(i, _)| i) {
        Some(Interp::Bary(b)) if all(Interp::Bary(b)) => AttrKind::Smooth(b),
        _ if all(Interp::Flat) => AttrKind::Flat,
        _ => AttrKind::PerVertex,
    })
}

impl Ctx<'_> {
    /// The SPIR-V element type of `carrier`.
    pub(super) fn carrier_ty(&mut self, carrier: Carrier) -> u32 {
        match carrier {
            Carrier::F32 => self.s.f32(),
            Carrier::U32 => self.s.u32(),
            Carrier::I32 => self.s.i32(),
        }
    }

    /// The scalar or vector type of one varying variable.
    pub(super) fn decl_ty(&mut self, d: Decl) -> u32 {
        let elem = self.carrier_ty(d.carrier);
        if d.comps == 1 { elem } else { self.s.vec(elem, u32::from(d.comps)) }
    }

    fn attr_var(&mut self, at: usize, d: Decl, kind: AttrKind) -> R<(u32, u32)> {
        let key = (d.location, d.component);
        if let Some(&v) = self.io.inputs.get(&key) {
            return Ok(v);
        }
        if d.carrier != Carrier::F32 && matches!(kind, AttrKind::Smooth(_)) {
            return Err(refuse_at(at, "interpolated integer attribute"));
        }
        let elem = self.decl_ty(d);
        let ty = if kind == AttrKind::PerVertex {
            self.s.cap(CAP_FRAGMENT_BARYCENTRIC_KHR);
            self.s.ext(EXT_BARYCENTRIC);
            let three = self.s.uc(3);
            self.s.ty(TypeKey::Array(elem, three, None))
        } else {
            elem
        };
        let var = self.s.global(storage::INPUT, ty);
        self.s.decorate(var, dec::LOCATION, &[d.location]);
        if d.component != 0 {
            self.s.decorate(var, DEC_COMPONENT, &[u32::from(d.component)]);
        }
        match kind {
            AttrKind::Flat => self.s.decorate(var, dec::FLAT, &[]),
            AttrKind::PerVertex => self.s.decorate(var, DEC_PER_VERTEX_KHR, &[]),
            AttrKind::Smooth(b) => {
                if !perspective(b) {
                    self.s.decorate(var, dec::NO_PERSPECTIVE, &[]);
                }
                match b {
                    BaryKind::PerspCentroid | BaryKind::LinearCentroid => {
                        self.s.decorate(var, dec::CENTROID, &[])
                    }
                    BaryKind::PerspSample | BaryKind::LinearSample => {
                        self.s.cap(cap::SAMPLE_RATE_SHADING);
                        self.s.decorate(var, dec::SAMPLE, &[])
                    }
                    _ => {}
                }
            }
        }
        let load = self.pre.op(&mut self.s, op::LOAD, ty, &[var]);
        self.io.inputs.insert(key, (var, load));
        Ok((var, load))
    }

    /// `Input::Attribute`: a 16-bit read counts `chan` in halves of the 32-bit channel.
    pub(super) fn attribute(&mut self, at: usize, ty: Ty, attr: u8, chan: u8, interp: Interp) -> R<u32> {
        let kind = *self
            .io
            .attr_kinds
            .get(&attr)
            .ok_or_else(|| refuse_at(at, "attribute without a declaration plan"))?;
        let (comp, high) = match ty {
            Ty::F16 => (chan / 2, chan % 2 == 1),
            Ty::F32 => (chan, false),
            _ => return Err(refuse_at(at, "attribute type")),
        };
        if comp >= 4 {
            return Err(refuse_at(at, "attribute channel"));
        }
        let location = match self.m.interface.varying(attr).map_err(|why| refuse_at(at, why))? {
            Some(v) if !v.per_primitive => v.location,
            _ => return Err(refuse_at(at, "an interpolated attribute the stage data does not list")),
        };
        let d = varying_decl(&self.m.interface.inputs, location, false, comp)
            .map_err(|why| refuse_at(at, why))?
            .ok_or_else(|| refuse_at(at, "attribute channel outside the input signature"))?;
        if d.carrier != Carrier::F32 && interp != Interp::Flat {
            return Err(refuse_at(at, "interpolated integer attribute"));
        }
        let (_, load) = self.attr_var(at, d, kind)?;
        let f = self.s.f32();
        let c = comp - d.component;
        let value = match (kind, interp) {
            (AttrKind::PerVertex, Interp::Flat) => self.vertex_value(load, d, 0, c, Ty::F32, false),
            (AttrKind::PerVertex, Interp::Param(n @ 0..=1)) => {
                let p0 = self.vertex_value(load, d, 0, c, ty, high);
                let pn = self.vertex_value(load, d, u32::from(n) + 1, c, ty, high);
                let diff = self.o(op::F_SUB, f, &[pn, p0]);
                if ty == Ty::F32 {
                    return Ok(diff);
                }
                let word = self.half_bits(diff);
                return self.from_bits32(word, ty);
            }
            (AttrKind::PerVertex, Interp::Bary(b)) if ty == Ty::F32 => {
                let p = [0, 1, 2].map(|n| self.vertex_value(load, d, n, c, ty, false));
                let p10 = self.o(op::F_SUB, f, &[p[1], p[0]]);
                let p20 = self.o(op::F_SUB, f, &[p[2], p[0]]);
                let (i, j) = (self.bary_weight(at, b, 0)?, self.bary_weight(at, b, 1)?);
                let first = self.g(glsl::FMA, f, &[p10, i, p[0]]);
                return Ok(self.g(glsl::FMA, f, &[p20, j, first]));
            }
            (AttrKind::Flat, Interp::Flat) | (AttrKind::Smooth(_), Interp::Bary(_)) => {
                self.decl_channel(load, d, &[], c)
            }
            _ => return Err(refuse_at(at, "attribute interpolation")),
        };
        if ty == Ty::F32 {
            return Ok(value);
        }
        let u = self.s.u32();
        let word = self.bitcast(u, value);
        let word = if high {
            let k = self.uc(16);
            self.uop(op::SHIFT_RIGHT_LOGICAL, word, k)
        } else {
            word
        };
        self.from_bits32(word, ty)
    }

    /// Channel `c` of the varying `d` loaded as `load` (under `outer` indices), as the `f32` of its bits.
    fn decl_channel(&mut self, load: u32, d: Decl, outer: &[u32], c: u8) -> u32 {
        let elem = self.carrier_ty(d.carrier);
        let mut path = vec![load];
        path.extend_from_slice(outer);
        if d.comps > 1 {
            path.push(u32::from(c));
        }
        let x = if path.len() == 1 { load } else { self.o(op::COMPOSITE_EXTRACT, elem, &path) };
        if d.carrier == Carrier::F32 {
            return x;
        }
        let f = self.s.f32();
        self.bitcast(f, x)
    }

    /// Channel `c` of vertex `n` of a per-vertex attribute as `f32`; a 16-bit read widens its half.
    fn vertex_value(&mut self, load: u32, d: Decl, n: u32, c: u8, ty: Ty, high: bool) -> u32 {
        let x = self.decl_channel(load, d, &[n], c);
        if ty != Ty::F16 {
            return x;
        }
        let f = self.s.f32();
        let u = self.s.u32();
        let word = self.bitcast(u, x);
        let f2 = self.s.vec(f, 2);
        let pair = self.g(GLSL_UNPACK_HALF_2X16, f2, &[word]);
        self.o(op::COMPOSITE_EXTRACT, f, &[pair, u32::from(high)])
    }

    /// `x` rounded to a half in the low 16 bits of a `u32`.
    fn half_bits(&mut self, x: u32) -> u32 {
        let f = self.s.f32();
        let f2 = self.s.vec(f, 2);
        let zero = self.s.fc(0.0);
        let pair = self.o(op::COMPOSITE_CONSTRUCT, f2, &[x, zero]);
        let u = self.s.u32();
        self.g(GLSL_PACK_HALF_2X16, u, &[pair])
    }

    /// Barycentric weight `i` (0 for i, 1 for j) of `kind`: components 1 and 2 of its builtin.
    pub(super) fn bary_weight(&mut self, at: usize, kind: BaryKind, i: u8) -> R<u32> {
        let (b, d) = bary_builtin(kind).ok_or_else(|| refuse_at(at, "pull-model barycentrics"))?;
        self.s.cap(CAP_FRAGMENT_BARYCENTRIC_KHR);
        self.s.ext(EXT_BARYCENTRIC);
        if d == dec::SAMPLE {
            self.s.cap(cap::SAMPLE_RATE_SHADING);
        }
        let f = self.s.f32();
        let f3 = self.s.vec(f, 3);
        let v3 = self.builtin(b, f3, d, false);
        Ok(self
            .pre
            .op(&mut self.s, op::COMPOSITE_EXTRACT, f, &[v3, u32::from(i) + 1]))
    }

    /// `VertexFetch`: the row's input location as raw dwords.
    pub(super) fn vertex_fetch(&mut self, at: usize, row: u8, comps: u8, result: Ty) -> R<(u32, u32)> {
        if self.m.stage != HwStage::Vs || !(1..=4).contains(&comps) {
            return Err(refuse_at(at, "vertex fetch shape"));
        }
        let location = u32::from(row);
        let comp = self.m.interface.inputs.iter().find(|s| s.location == location).and_then(|s| s.comp);
        let carrier = Carrier::target(comp);
        let elem = self.carrier_ty(carrier);
        let v4 = self.s.vec(elem, 4);
        let (_, load) = match self.io.inputs.get(&(location, 0)) {
            Some(&v) => v,
            None => {
                let var = self.s.global(storage::INPUT, v4);
                self.s.decorate(var, dec::LOCATION, &[location]);
                let load = self.pre.op(&mut self.s, op::LOAD, v4, &[var]);
                self.io.inputs.insert((location, 0), (var, load));
                (var, load)
            }
        };
        let u = self.s.u32();
        let mut words = Vec::new();
        for k in 0..u32::from(comps) {
            let x = self.o(op::COMPOSITE_EXTRACT, elem, &[load, k]);
            words.push(if carrier == Carrier::U32 { x } else { self.bitcast(u, x) });
        }
        let ty = self.repr(result)?;
        let id = if comps == 1 {
            words[0]
        } else {
            self.o(op::COMPOSITE_CONSTRUCT, ty, &words)
        };
        Ok((ty, id))
    }
}
