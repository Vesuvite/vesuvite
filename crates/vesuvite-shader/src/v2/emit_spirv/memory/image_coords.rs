use super::*;

/// One component of a cube direction from face coordinates `u = 2s - 3`, `v = 2t - 3`.
#[derive(Clone, Copy, Debug)]
pub(super) enum CubeTerm {
    One,
    MinusOne,
    U,
    NegU,
    V,
    NegV,
}

/// Direction `(x, y, z)` per RDNA2 face id `+X, -X, +Y, -Y, +Z, -Z`; faces 6 and 7 read as `+X`.
pub(super) const CUBE_DIRECTION: [[CubeTerm; 6]; 3] = {
    use CubeTerm::*;
    [[One, MinusOne, U, U, U, NegU], [NegV, NegV, One, MinusOne, NegV, NegV], [NegU, U, V, NegV, One, MinusOne]]
};

impl Ctx<'_> {
    /// A texel pointer for atomics: `u32`/`i32` into an `R32ui`/`R32i` storage view, `u64` into `R64ui` when `wide`; a `sample` makes the view multisampled.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mem_texel_pointer(
        &mut self,
        dim: u32,
        arrayed: bool,
        signed: bool,
        wide: bool,
        slot: u32,
        c: u32,
        sample: Option<u32>,
    ) -> u32 {
        // 64-bit views are R64ui; signed min/max pick their opcode, not the view's sign.
        let signed = signed && !wide;
        let ms = sample.is_some();
        let key = VarKey::AtomicImage { dim, arrayed, ms, signed, wide };
        let elem = match (wide, signed) {
            (true, _) => self.mem_u64t(),
            (false, true) => self.s.i32(),
            (false, false) => self.s.u32(),
        };
        if wide {
            self.s.cap(x::INT64_IMAGE_EXT);
            self.s.cap(cap::INT64_ATOMICS);
            self.s.ext("SPV_EXT_shader_image_int64");
        }
        let img = match self.mem.atomic_images.get(&key) {
            Some(&i) => i,
            None => {
                let id = self.s.id();
                let format = match (wide, signed) {
                    (true, _) => x::FORMAT_R64UI,
                    (false, true) => x::FORMAT_R32I,
                    (false, false) => x::FORMAT_R32UI,
                };
                inst(
                    &mut self.s.globals,
                    op::TYPE_IMAGE,
                    &[id, elem, dim, 0, u32::from(arrayed), u32::from(ms), 2, format],
                );
                self.mem.atomic_images.insert(key, id);
                id
            }
        };
        self.s.cap(cap::STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING);
        let binding = if dim == DIM_BUFFER { BIND_STORAGE_TEXEL } else { BIND_STORAGE_IMAGE };
        self.mem_image_shape_caps(dim, true, arrayed, ms);
        let var = self.mem_set0(key, img, storage::UNIFORM_CONSTANT, binding);
        let pi = self.s.ptr(storage::UNIFORM_CONSTANT, img);
        let chain = self.o(op::ACCESS_CHAIN, pi, &[var, slot]);
        self.mem_non_uniform(chain, slot);
        let pt = self.s.ptr(storage::IMAGE, elem);
        let s = sample.unwrap_or_else(|| self.uc(0));
        let p = self.o(op::IMAGE_TEXEL_POINTER, pt, &[chain, c, s]);
        self.mem_non_uniform(p, slot)
    }

    /// Integer coordinates (and the MSAA sample index split off the end).
    pub(super) fn mem_int_coords(&mut self, coords: &[ValueId], ms: bool, a16: bool) -> R<(u32, Option<u32>)> {
        let i = self.s.i32();
        let mut ids = Vec::new();
        for &c in coords {
            let x = self.val(c);
            let w = if a16 {
                let t = self.value(c).ty;
                self.bits32(x, t)?
            } else {
                x
            };
            ids.push(self.bitcast(i, w));
        }
        let sample = if ms { ids.pop() } else { None };
        let c = match ids.len() {
            0 => return Err(no("image access without coordinates")),
            1 => ids[0],
            n => {
                let v = self.s.vec(i, n as u32);
                self.o(op::COMPOSITE_CONSTRUCT, v, &ids)
            }
        };
        Ok((c, sample))
    }

    /// A scalar float operand: f32, or an `a16` binary16 widened to f32.
    pub(super) fn mem_float_of(&mut self, v: ValueId) -> R<u32> {
        let x = self.val(v);
        let f = self.s.f32();
        Ok(match self.value(v).ty {
            Ty::S(Scalar::F32) => x,
            Ty::S(Scalar::F16) if self.native_half => self.o(op::F_CONVERT, f, &[x]),
            Ty::S(Scalar::F16) => self.mem_half_value(x),
            Ty::S(Scalar::U32) => self.bitcast(f, x),
            _ => return Err(no("float image operand")),
        })
    }

    pub(super) fn mem_float_coords(&mut self, coords: &[ValueId], a16: bool) -> R<u32> {
        let _ = a16;
        let mut ids = Vec::new();
        for &c in coords {
            ids.push(self.mem_float_of(c)?);
        }
        let f = self.s.f32();
        Ok(match ids.len() {
            0 => return Err(no("image access without coordinates")),
            1 => ids[0],
            n => {
                let v = self.s.vec(f, n as u32);
                self.o(op::COMPOSITE_CONSTRUCT, v, &ids)
            }
        })
    }

    /// RDNA2 cube addressing `(s, t, slice * 8 + face)`, `s` and `t` in `[1, 2]` as `v_cubesc/tc / |ma| + 1.5` leave
    /// them, as the SPIR-V direction on the unit cube (plus the layer when arrayed). Face-space gradients
    /// `(ds, dt)` per axis map through the same face to direction gradients `(2ds, 2dt, 0)`, exact since `|ma| = 1`.
    pub(super) fn mem_cube_coords(
        &mut self,
        coords: &[ValueId],
        arrayed: bool,
        gradients: &[ValueId],
    ) -> R<(u32, Vec<u32>)> {
        let &[s, t, z] = coords else {
            return Err(no("cube sampling without (s, t, face) coordinates"));
        };
        let (f, u) = (self.s.f32(), self.s.u32());
        let [s, t, z] = [self.mem_float_of(s)?, self.mem_float_of(t)?, self.mem_float_of(z)?];
        let (two, three, eighth, eight) = (self.s.fc(2.0), self.s.fc(3.0), self.s.fc(0.125), self.s.fc(8.0));
        let face_coord = |c: &mut Self, x: u32| {
            let d = c.bin(op::F_MUL, f, x, two);
            c.bin(op::F_SUB, f, d, three)
        };
        let (a, b) = (face_coord(self, s), face_coord(self, t));
        let scaled = self.bin(op::F_MUL, f, z, eighth);
        let slice = self.g(glsl::FLOOR, f, &[scaled]);
        let base = self.bin(op::F_MUL, f, slice, eight);
        let within = self.bin(op::F_SUB, f, z, base);
        let face = self.o(op::CONVERT_F_TO_U, u, &[within]);
        let (one, minus) = (self.s.fc(1.0), self.s.fc(-1.0));
        let mut parts = self.mem_cube_direction(face, a, b, [one, minus]);
        if arrayed {
            parts.push(slice);
        }
        let v = self.s.vec(f, parts.len() as u32);
        let direction = self.o(op::COMPOSITE_CONSTRUCT, v, &parts);
        let grads = match gradients {
            [] => Vec::new(),
            [dsx, dtx, dsy, dty] => {
                let (zero, v3) = (self.s.fc(0.0), self.s.vec(f, 3));
                let mut out = Vec::with_capacity(2);
                for (ds, dt) in [(*dsx, *dtx), (*dsy, *dty)] {
                    let [ds, dt] = [self.mem_float_of(ds)?, self.mem_float_of(dt)?];
                    let (da, db) = (self.bin(op::F_MUL, f, ds, two), self.bin(op::F_MUL, f, dt, two));
                    let g = self.mem_cube_direction(face, da, db, [zero, zero]);
                    out.push(self.o(op::COMPOSITE_CONSTRUCT, v3, &g));
                }
                out
            }
            _ => return Err(no("cube gradients other than (ds, dt) per axis")),
        };
        Ok((direction, grads))
    }

    /// `CUBE_DIRECTION` of face id `face` at face terms `(a, b)`, with `major` the `[One, MinusOne]` terms.
    fn mem_cube_direction(&mut self, face: u32, a: u32, b: u32, major: [u32; 2]) -> Vec<u32> {
        let (f, bt) = (self.s.f32(), self.s.bool());
        let (na, nb) = (self.o(op::F_NEGATE, f, &[a]), self.o(op::F_NEGATE, f, &[b]));
        let term = |t: CubeTerm| match t {
            CubeTerm::One => major[0],
            CubeTerm::MinusOne => major[1],
            CubeTerm::U => a,
            CubeTerm::NegU => na,
            CubeTerm::V => b,
            CubeTerm::NegV => nb,
        };
        let mut parts = Vec::with_capacity(4);
        for row in CUBE_DIRECTION {
            let mut r = term(row[0]);
            for (n, &x) in row.iter().enumerate().skip(1) {
                let k = self.uc(n as u32);
                let on = self.bin(op::I_EQUAL, bt, face, k);
                r = self.sel(f, on, term(x), r);
            }
            parts.push(r);
        }
        parts
    }

    pub(super) fn mem_sampled_image(&mut self, m: &MemAccess, key: VarKey, src: ImageSource) -> R<(u32, u32)> {
        if m.flags.unorm {
            return Err(no("unnormalized sampling coordinates"));
        }
        let VarKey::Image { dim, arrayed, ms, texel, .. } = key else {
            unreachable!()
        };
        if ms || dim == DIM_BUFFER {
            return Err(no("sampling a multisampled or buffer view"));
        }
        let compare = matches!(
            m.op,
            MemOp::Image(ImageOp::Sample { kind: SampleKind::Compare, .. } | ImageOp::Gather4 { kind: SampleKind::Compare, .. })
        );
        let key = VarKey::Image { dim, arrayed, ms, texel, storage: false, depth: compare };
        let s = m.sampler.ok_or_else(|| no("sample without a sampler"))?;
        let (sm, sampler_uniform) = match self.value(s).op {
            Op::Host(HostOp::BindHandle { key: HandleKey::Sampler, .. }) => {
                let sm = self.val(s);
                let uniform = self.desc_flags(s).contains(DescFlags::UNIFORM_SLOT)
                    || !self.mem.non_uniform.contains(&sm);
                (sm, uniform)
            }
            _ => match self.m.immediate_sampler_words(s) {
                Some(words) => {
                    let var = self.mem_static_sampler(words, compare)?;
                    let sm = if let Some(&cached) = self.mem.static_sampler_loads.get(&var) {
                        cached
                    } else {
                        let t = self.s.ty(TypeKey::Sampler);
                        let loaded = self.mem_in_pre(|c| c.o(op::LOAD, t, &[var]));
                        self.mem.static_sampler_loads.insert(var, loaded);
                        loaded
                    };
                    (sm, true)
                }
                None => return Err(no("unlowered sampler descriptor in emit_spirv")),
            },
        };
        let (h, img_uniform) = match src {
            ImageSource::Handle { h, uniform } => (h, uniform),
            ImageSource::Slot(slot) => (self.mem_image_handle(key, slot), self.mem.uniform_slots.contains(&slot)),
        };
        let sampled = self.mem_texel_ty(texel);
        let img = self.s.ty(TypeKey::Image { sampled, dim, arrayed, ms, storage: false, depth: compare });
        let sit = self.s.ty(TypeKey::SampledImage(img));
        let si = self.o(op::SAMPLED_IMAGE, sit, &[h, sm]);
        if !(sampler_uniform && img_uniform) && self.mem.non_uniform.insert(si) {
            self.s.decorate(si, dec::NON_UNIFORM, &[]);
        }
        Ok((si, dim))
    }
}
