use super::*;

impl Ctx<'_> {
    pub(super) fn emit_sample(&mut self, m: &MemAccess, key: VarKey, src: ImageSource, p: SampleParts<'_>) -> R<u32> {
        if p.gather && matches!(p.mode, LodMode::Lod) && !p.clamp {
            return self.mem_gather_level(m, key, src, p);
        }
        let (si, dim) = self.mem_sampled_image(m, key, src)?;
        if dim == 3 && p.offset.is_some() {
            return Err(no("cube sampling with a texel offset"));
        }
        let implicit = matches!(p.mode, LodMode::Implicit | LodMode::Bias);
        if implicit && !self.mem_derivatives() {
            return Err(no("implicit LOD outside a pixel shader or certified compute derivative group"));
        }
        if p.gather && (matches!(p.mode, LodMode::Lod | LodMode::Bias | LodMode::Grad) || p.clamp) {
            return Err(no("a gather at an explicit level, bias, gradient or LOD clamp"));
        }
        let VarKey::Image { texel, arrayed, .. } = key else { unreachable!() };
        let cube_grads = if p.mode == LodMode::Grad { p.gradients } else { &[] };
        let (c, cube_grads) = if dim == 3 {
            self.mem_cube_coords(p.coords, arrayed, cube_grads)?
        } else {
            (self.mem_float_coords(p.coords, m.flags.a16)?, Vec::new())
        };
        let dynamic = p.offset.filter(|&o| !p.gather && !matches!(self.value(o).op, Op::Bits(_)));
        let mut mask = 0;
        let mut ops = Vec::new();
        if let (LodMode::Bias, Some(b), None) = (p.mode, p.bias, dynamic) {
            mask |= IO_BIAS;
            ops.push(self.mem_float_of(b)?);
        }
        match (p.mode, p.lod) {
            (LodMode::Lod, Some(l)) => {
                mask |= IO_LOD;
                ops.push(self.mem_float_of(l)?);
            }
            // OpImageGather always reads the base level and SPIR-V forbids a Lod operand on it.
            (LodMode::Zero, _) if p.gather => {}
            (LodMode::Zero, _) => {
                mask |= IO_LOD;
                ops.push(self.s.fc(0.0));
            }
            (LodMode::Grad, _) if dim == 3 => {
                mask |= IO_GRAD;
                ops.extend(cube_grads);
            }
            (LodMode::Grad, _) => {
                let n = p.gradients.len() / 2;
                if n == 0 || p.gradients.len() % 2 != 0 {
                    return Err(no("gradient operand shape"));
                }
                mask |= IO_GRAD;
                for half in p.gradients.chunks(n) {
                    let g = self.mem_float_coords(half, m.flags.a16)?;
                    ops.push(g);
                }
            }
            (LodMode::Lod, None) => return Err(no("explicit LOD without a value")),
            _ => {}
        }
        let mut c = c;
        if let Some(o) = dynamic {
            let grads;
            (c, grads) = self.mem_dynamic_offset(si, key, c, o, &p)?;
            if !grads.is_empty() {
                mask |= IO_GRAD;
                ops.extend(grads);
            }
        } else if let Some(o) = p.offset {
            let n = spatial(dim);
            let i = self.s.i32();
            let constant = matches!(self.value(o).op, Op::Bits(_));
            let parts = self.mem_offset_ints(o, n);
            ops.push(match (n, constant) {
                (1, _) => parts[0],
                (_, true) => {
                    let v = self.s.vec(i, n);
                    self.s.composite(v, &parts)
                }
                (_, false) => {
                    let v = self.s.vec(i, n);
                    self.o(op::COMPOSITE_CONSTRUCT, v, &parts)
                }
            });
            if constant {
                mask |= IO_CONST_OFFSET;
            } else {
                self.s.cap(x::IMAGE_GATHER_EXTENDED);
                mask |= IO_OFFSET;
            }
        }
        if p.clamp {
            let l = p.lod.ok_or_else(|| no("LOD clamp without a value"))?;
            self.s.cap(cap::MIN_LOD);
            mask |= IO_MIN_LOD;
            ops.push(self.mem_float_of(l)?);
        }
        let compare = p.kind == SampleKind::Compare;
        let dref = match (compare, p.compare) {
            (true, Some(z)) => Some(self.mem_float_of(z)?),
            (true, None) => return Err(no("depth compare without a reference")),
            _ => None,
        };
        let ct = self.mem_texel_ty(texel);
        let v4 = self.s.vec(ct, 4);
        let mut args = vec![si, c];
        let ty = m.result.ok_or_else(|| no("sample without a result"))?;
        let texel_id = if p.gather {
            match dref {
                Some(z) => args.push(z),
                None => {
                    let comp = (0..4).find(|i| m.dmask >> i & 1 != 0).unwrap_or(0);
                    args.push(self.uc(comp));
                }
            }
            if mask != 0 {
                args.push(mask);
                args.extend(&ops);
            }
            let o = if dref.is_some() { op::IMAGE_DREF_GATHER } else { op::IMAGE_GATHER };
            self.mem_image_op(o, v4, &args)
        } else {
            let explicit = !implicit || dynamic.is_some();
            let o = match (dref.is_some(), explicit) {
                (false, false) => op::IMAGE_SAMPLE_IMPLICIT_LOD,
                (false, true) => op::IMAGE_SAMPLE_EXPLICIT_LOD,
                (true, false) => op::IMAGE_SAMPLE_DREF_IMPLICIT_LOD,
                (true, true) => op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD,
            };
            if let Some(z) = dref {
                args.push(z);
            }
            if mask != 0 {
                args.push(mask);
                args.extend(&ops);
            }
            if dref.is_some() {
                let f = self.s.f32();
                let r = self.mem_image_op(o, f, &args);
                let zero = self.s.fc(0.0);
                self.o(op::COMPOSITE_CONSTRUCT, v4, &[r, zero, zero, zero])
            } else {
                self.mem_image_op(o, v4, &args)
            }
        };
        let channels = if p.gather { vec![0, 1, 2, 3] } else { Self::mem_channels(m.dmask) };
        self.mem_texel_result(texel_id, texel, &channels, ty, m.flags.d16)
    }

    /// A runtime texel offset (SPIR-V samples take only constant ones): shift the coordinates by `offset / size` at
    /// the view level the sample reads, with an implicit LOD made explicit from the unshifted coordinates' gradients.
    fn mem_dynamic_offset(
        &mut self,
        si: u32,
        key: VarKey,
        c: u32,
        o: ValueId,
        p: &SampleParts<'_>,
    ) -> R<(u32, Vec<u32>)> {
        let VarKey::Image { dim, arrayed, texel, .. } = key else { unreachable!() };
        let depth = p.kind == SampleKind::Compare;
        let (n, len) = (spatial(dim), p.coords.len() as u32);
        let (f, u, i) = (self.s.f32(), self.s.u32(), self.s.i32());
        let mut cs: Vec<u32> = match len {
            1 => vec![c],
            _ => (0..len).map(|k| self.o(op::COMPOSITE_EXTRACT, f, &[c, k])).collect(),
        };
        let space_ty = if n == 1 { f } else { self.s.vec(f, n) };
        let space = match (n, len) {
            (n, len) if n == len => c,
            (1, _) => cs[0],
            _ => self.o(op::COMPOSITE_CONSTRUCT, space_ty, &cs[..n as usize]),
        };
        self.s.cap(cap::IMAGE_QUERY);
        let img_ty = {
            let sampled = self.mem_texel_ty(texel);
            self.s.ty(TypeKey::Image { sampled, dim, arrayed, ms: false, storage: false, depth })
        };
        let h = self.o(OP_IMAGE, img_ty, &[si]);
        if self.mem.non_uniform.contains(&si) && self.mem.non_uniform.insert(h) {
            self.s.decorate(h, dec::NON_UNIFORM, &[]);
        }
        let mut grads = Vec::new();
        let level = match p.mode {
            LodMode::Lod => self.mem_float_of(p.lod.ok_or_else(|| no("explicit LOD without a value"))?)?,
            LodMode::Zero => self.s.fc(0.0),
            LodMode::Implicit | LodMode::Bias => {
                let q = {
                    let v2 = self.s.vec(f, 2);
                    self.o(op::IMAGE_QUERY_LOD, v2, &[si, space])
                };
                let (dx, dy) = (self.o(OP_DPDX, space_ty, &[space]), self.o(OP_DPDY, space_ty, &[space]));
                if p.mode == LodMode::Bias {
                    let b = self.mem_float_of(p.bias.ok_or_else(|| no("LOD bias without a value"))?)?;
                    let scale = self.g(glsl::EXP2, f, &[b]);
                    let scale = match n {
                        1 => scale,
                        _ => self.o(op::COMPOSITE_CONSTRUCT, space_ty, &vec![scale; n as usize]),
                    };
                    grads = vec![self.bin(op::F_MUL, space_ty, dx, scale), self.bin(op::F_MUL, space_ty, dy, scale)];
                    let raw = self.o(op::COMPOSITE_EXTRACT, f, &[q, 1]);
                    self.bin(op::F_ADD, f, raw, b)
                } else {
                    grads = vec![dx, dy];
                    self.o(op::COMPOSITE_EXTRACT, f, &[q, 0])
                }
            }
            LodMode::Grad => {
                if p.gradients.len() != 2 * n as usize {
                    return Err(no("gradient operand shape"));
                }
                let zero = self.s.ic(0);
                let size0 = self.mem_query_size(h, zero, n, arrayed);
                let mut rho = None;
                for k in 0..n as usize {
                    let w = self.o(op::CONVERT_S_TO_F, f, &[size0[k]]);
                    for g in [p.gradients[k], p.gradients[n as usize + k]] {
                        let g = self.mem_float_of(g)?;
                        let t = self.bin(op::F_MUL, f, g, w);
                        let t = self.g(glsl::F_ABS, f, &[t]);
                        rho = Some(match rho {
                            None => t,
                            Some(r) => self.g(glsl::N_MAX, f, &[r, t]),
                        });
                    }
                }
                let rho = rho.ok_or_else(|| no("gradient operand shape"))?;
                self.g(glsl::LOG2, f, &[rho])
            }
        };
        let level = match (p.clamp, p.lod) {
            (true, Some(l)) => {
                let ml = self.mem_float_of(l)?;
                self.g(glsl::N_MAX, f, &[level, ml])
            }
            (true, None) => return Err(no("LOD clamp without a value")),
            _ => level,
        };
        let (one, zero_f, half_f) = (self.uc(1), self.s.fc(0.0), self.s.fc(0.5));
        let levels = self.o(op::IMAGE_QUERY_LEVELS, u, &[h]);
        let levels = self.g(glsl::U_MAX, u, &[levels, one]);
        let max_mip = self.bin(op::I_SUB, u, levels, one);
        let max_mip_f = self.o(op::CONVERT_U_TO_F, f, &[max_mip]);
        let l = self.g(glsl::N_MAX, f, &[level, zero_f]);
        let l = self.g(glsl::N_MIN, f, &[l, max_mip_f]);
        let l = self.bin(op::F_ADD, f, l, half_f);
        let l = self.g(glsl::FLOOR, f, &[l]);
        let mip = self.o(op::CONVERT_F_TO_U, u, &[l]);
        let mip = self.g(glsl::U_MIN, u, &[mip, max_mip]);
        let mip = self.bitcast(i, mip);
        let size = self.mem_query_size(h, mip, n, arrayed);
        let offsets = self.mem_offset_ints(o, n);
        for k in 0..n as usize {
            let of = self.o(op::CONVERT_S_TO_F, f, &[offsets[k]]);
            let extent = self.o(op::CONVERT_S_TO_F, f, &[size[k]]);
            let delta = self.bin(op::F_DIV, f, of, extent);
            cs[k] = self.bin(op::F_ADD, f, cs[k], delta);
        }
        let shifted = match len {
            1 => cs[0],
            _ => {
                let v = self.s.vec(f, len);
                self.o(op::COMPOSITE_CONSTRUCT, v, &cs)
            }
        };
        Ok((shifted, grads))
    }

    /// The first `n` extents of image `h` at signed level `lod`.
    fn mem_query_size(&mut self, h: u32, lod: u32, n: u32, arrayed: bool) -> Vec<u32> {
        let i = self.s.i32();
        let width = n + u32::from(arrayed);
        let ty = if width == 1 { i } else { self.s.vec(i, width) };
        let size = self.o(op::IMAGE_QUERY_SIZE_LOD, ty, &[h, lod]);
        match width {
            1 => vec![size],
            _ => (0..n).map(|k| self.o(op::COMPOSITE_EXTRACT, i, &[size, k])).collect(),
        }
    }

    /// `image_gather4_l`: SPIR-V gathers only the base level, so fetch the 2×2 footprint at the nearest level of `lod`.
    fn mem_gather_level(&mut self, m: &MemAccess, key: VarKey, src: ImageSource, p: SampleParts<'_>) -> R<u32> {
        let VarKey::Image { dim, arrayed, ms, texel, .. } = key else {
            unreachable!()
        };
        if m.flags.unorm {
            return Err(no("unnormalized sampling coordinates"));
        }
        if ms || dim != spv_dim(ImageDim::D2) {
            return Err(no("an explicit-level gather off a 2D view"));
        }
        if p.kind == SampleKind::Compare {
            return Err(no("a depth-compare gather at an explicit level"));
        }
        let s = m.sampler.ok_or_else(|| no("sample without a sampler"))?;
        let Some(words) = self.m.immediate_sampler_words(s) else {
            return Err(no("an explicit-level gather through a heap sampler"));
        };
        // SQ_TEX_CLAMP: wrap, mirror, clamp to the last texel, mirror once, clamp to a half or a whole border.
        let modes = [words[0] & 7, words[0] >> 3 & 7];
        if modes.iter().any(|&a| a == 5 || a == 7) {
            return Err(no("an explicit-level gather mirroring once into a border"));
        }
        let border = match words[3] >> 30 {
            3 if modes.iter().any(|&a| a >= 4) => return Err(no("custom sampler border colour")),
            b => b,
        };
        let lod = p.lod.ok_or_else(|| no("explicit LOD without a value"))?;
        if p.coords.len() != 2 + usize::from(arrayed) {
            return Err(no("gather coordinate count"));
        }
        let lod = self.mem_float_of(lod)?;
        let mut cs = Vec::new();
        for &c in p.coords {
            cs.push(self.mem_float_of(c)?);
        }
        let offsets = p.offset.map(|o| self.mem_offset_ints(o, 2));
        self.s.cap(cap::IMAGE_QUERY);
        let h = match src {
            ImageSource::Handle { h, .. } => h,
            ImageSource::Slot(slot) => {
                self.mem_image_handle(VarKey::Image { dim, arrayed, ms, texel, storage: false, depth: false }, slot)
            }
        };
        let (f, i) = (self.s.f32(), self.s.i32());
        let (zero_f, half_f, one_i) = (self.s.fc(0.0), self.s.fc(0.5), self.s.ic(1));
        let levels = self.o(op::IMAGE_QUERY_LEVELS, i, &[h]);
        let levels = self.g(glsl::S_MAX, i, &[levels, one_i]);
        let max_mip = self.bin(op::I_SUB, i, levels, one_i);
        let max_mip_f = self.o(op::CONVERT_S_TO_F, f, &[max_mip]);
        let l = self.g(glsl::N_MAX, f, &[lod, zero_f]);
        let l = self.g(glsl::N_MIN, f, &[l, max_mip_f]);
        let l = self.g(glsl::ROUND_EVEN, f, &[l]);
        let mip = self.o(op::CONVERT_F_TO_S, i, &[l]);
        let mip = self.g(glsl::S_MIN, i, &[mip, max_mip]);
        let n = 2 + u32::from(arrayed);
        let iv = self.s.vec(i, n);
        let size = self.o(op::IMAGE_QUERY_SIZE_LOD, iv, &[h, mip]);
        let (mut lo, mut hi, mut inside) = ([0; 2], [0; 2], [None; 2]);
        for k in 0..2 {
            let e = self.o(op::COMPOSITE_EXTRACT, i, &[size, k as u32]);
            let extent = self.g(glsl::S_MAX, i, &[e, one_i]);
            let extent_f = self.o(op::CONVERT_S_TO_F, f, &[extent]);
            let t = self.bin(op::F_MUL, f, cs[k], extent_f);
            let t = self.bin(op::F_SUB, f, t, half_f);
            let first = self.g(glsl::FLOOR, f, &[t]);
            (lo[k], hi[k], inside[k]) = self.mem_gather_axis(first, extent, modes[k], offsets.as_ref().map(|o| o[k]));
        }
        let layer = if arrayed {
            let e = self.o(op::COMPOSITE_EXTRACT, i, &[size, 2]);
            let layers = self.g(glsl::S_MAX, i, &[e, one_i]);
            let last = self.bin(op::I_SUB, i, layers, one_i);
            let last_f = self.o(op::CONVERT_S_TO_F, f, &[last]);
            let r = self.g(glsl::ROUND_EVEN, f, &[cs[2]]);
            let r = self.g(glsl::N_MAX, f, &[r, zero_f]);
            let r = self.g(glsl::N_MIN, f, &[r, last_f]);
            Some(self.o(op::CONVERT_F_TO_S, i, &[r]))
        } else {
            None
        };
        let comp = (0..4).find(|b| m.dmask >> b & 1 != 0).unwrap_or(0);
        let ct = self.mem_texel_ty(texel);
        let v4 = self.s.vec(ct, 4);
        // Transparent black, opaque black or opaque white, in the gathered channel.
        let lit = border == 2 || (border == 1 && comp == 3);
        let edge = match (texel, lit) {
            (Texel::Float, l) => self.s.fc(if l { 1.0 } else { 0.0 }),
            (Texel::Uint, l) => self.uc(u32::from(l)),
            (Texel::Sint, l) => self.s.ic(i32::from(l)),
        };
        // RDNA2 gather order: (x, y+1), (x+1, y+1), (x+1, y), (x, y).
        let corners = [(0, 1), (1, 1), (1, 0), (0, 0)];
        let mut g = [0; 4];
        let mut fetches = [(0, 0); 4];
        for ((out, fetch), (sx, sy)) in g.iter_mut().zip(&mut fetches).zip(corners) {
            let pick = |a: [u32; 2], b: [u32; 2], s: usize| if s == 0 { a } else { b };
            let (x, y) = (pick(lo, hi, sx)[0], pick(lo, hi, sy)[1]);
            let mut c = vec![x, y];
            c.extend(layer);
            let cv = self.o(op::COMPOSITE_CONSTRUCT, iv, &c);
            let t = self.o(op::IMAGE_FETCH, v4, &[h, cv, IO_LOD, mip]);
            *fetch = (cv, t);
            let texel = self.o(op::COMPOSITE_EXTRACT, ct, &[t, comp]);
            let ok = match (inside[0].map(|v| v[sx]), inside[1].map(|v| v[sy])) {
                (Some(a), Some(b)) => Some(self.band(a, b)),
                (a, b) => a.or(b),
            };
            *out = match ok {
                Some(ok) => self.sel(ct, ok, texel, edge),
                None => texel,
            };
        }
        let all = self.o(op::COMPOSITE_CONSTRUCT, v4, &g);
        self.mem.footprint = Some((h, fetches, all));
        let ty = m.result.ok_or_else(|| no("sample without a result"))?;
        self.mem_texel_result(all, texel, &[0, 1, 2, 3], ty, m.flags.d16)
    }

    /// One axis of the footprint from `floor(u * extent - 0.5)` under `mode`: both indices, and in border modes whether each is inside.
    fn mem_gather_axis(&mut self, first: u32, extent: u32, mode: u32, offset: Option<u32>) -> (u32, u32, Option<[u32; 2]>) {
        let (f, i, b) = (self.s.f32(), self.s.i32(), self.s.bool());
        let (zero_f, zero_i, one_i) = (self.s.fc(0.0), self.s.ic(0), self.s.ic(1));
        let nan = self.o(op::IS_NAN, b, &[first]);
        let inf = self.o(op::IS_INF, b, &[first]);
        let bad = self.bor(nan, inf);
        let first = self.sel(f, bad, zero_f, first);
        let last = self.bin(op::I_SUB, i, extent, one_i);
        let period = match mode {
            1 => self.bin(op::I_ADD, i, extent, extent),
            _ => extent,
        };
        // Bring the float into i32 range before converting: reduce by the period, or clamp just past the edges.
        let reduced = if mode <= 1 {
            let pf = self.o(op::CONVERT_S_TO_F, f, &[period]);
            let q = self.bin(op::F_DIV, f, first, pf);
            let q = self.g(glsl::FLOOR, f, &[q]);
            let whole = self.bin(op::F_MUL, f, q, pf);
            self.bin(op::F_SUB, f, first, whole)
        } else {
            let pad = self.s.ic(64);
            let edge = self.bin(op::I_ADD, i, last, pad);
            let hi_f = self.o(op::CONVERT_S_TO_F, f, &[edge]);
            let lo_f = self.o(op::F_NEGATE, f, &[hi_f]);
            let c = self.g(glsl::N_MAX, f, &[first, lo_f]);
            self.g(glsl::N_MIN, f, &[c, hi_f])
        };
        let x0 = self.o(op::CONVERT_F_TO_S, i, &[reduced]);
        let x0 = match offset {
            Some(o) => self.bin(op::I_ADD, i, x0, o),
            None => x0,
        };
        // A half border admits one border texel past each edge.
        let x0 = if mode == 4 {
            let below = self.s.ic(-1);
            let x = self.g(glsl::S_MAX, i, &[x0, below]);
            self.g(glsl::S_MIN, i, &[x, extent])
        } else {
            x0
        };
        let x1 = self.bin(op::I_ADD, i, x0, one_i);
        let fold = |c: &mut Self, x: u32| -> u32 {
            match mode {
                0 => c.bin(x::S_MOD, i, x, extent),
                1 => {
                    let m = c.bin(x::S_MOD, i, x, period);
                    let back = c.icmp(op::S_GREATER_THAN_EQUAL, m, extent);
                    let top = c.bin(op::I_SUB, i, period, one_i);
                    let r = c.bin(op::I_SUB, i, top, m);
                    c.sel(i, back, r, m)
                }
                _ => {
                    let x = if mode == 3 {
                        let neg = c.icmp(op::S_LESS_THAN, x, zero_i);
                        let flipped = c.o(op::NOT, i, &[x]);
                        c.sel(i, neg, flipped, x)
                    } else {
                        x
                    };
                    let x = c.g(glsl::S_MAX, i, &[x, zero_i]);
                    c.g(glsl::S_MIN, i, &[x, last])
                }
            }
        };
        let inside = (mode >= 4).then(|| [x0, x1].map(|x| self.icmp(op::U_LESS_THAN, x, extent)));
        (fold(self, x0), fold(self, x1), inside)
    }

    /// The per-axis signed 6-bit texel offsets packed one per byte in `o`, as `i32` ids.
    fn mem_offset_ints(&mut self, o: ValueId, n: u32) -> Vec<u32> {
        let i = self.s.i32();
        match self.value(o).op {
            Op::Bits(bits) => (0..n).map(|k| self.s.ic(((((bits >> (8 * k)) & 0x3f) as i32) << 26) >> 26)).collect(),
            _ => {
                let w = self.val(o);
                (0..n)
                    .map(|k| {
                        let sh = self.uc(8 * k);
                        let s = self.uop(op::SHIFT_RIGHT_LOGICAL, w, sh);
                        let e = self.sext(s, 6);
                        self.bitcast(i, e)
                    })
                    .collect()
            }
        }
    }

    /// `image_get_resinfo`: width, height, depth or layers, then mip levels, selected by dmask.
    pub(super) fn emit_resinfo(&mut self, m: &MemAccess, key: VarKey, src: ImageSource, lod: Option<ValueId>) -> R<u32> {
        self.s.cap(cap::IMAGE_QUERY);
        let VarKey::Image { dim, arrayed, ms, storage: st, .. } = key else {
            unreachable!()
        };
        let h = match src {
            ImageSource::Handle { h, .. } => h,
            ImageSource::Slot(slot) => self.mem_image_handle(key, slot),
        };
        let i = self.s.i32();
        let u = self.s.u32();
        let n = spatial(dim) - u32::from(dim == 3) + u32::from(arrayed);
        let size_ty = if n == 1 { i } else { self.s.vec(i, n) };
        let lodded = !st && !ms && dim != DIM_BUFFER;
        let size = if lodded {
            let l = match lod {
                Some(l) => self.val(l),
                None => self.uc(0),
            };
            let li = self.bitcast(i, l);
            self.mem_image_op(op::IMAGE_QUERY_SIZE_LOD, size_ty, &[h, li])
        } else {
            self.mem_image_op(op::IMAGE_QUERY_SIZE, size_ty, &[h])
        };
        let zero = self.uc(0);
        let mut words = [zero; 4];
        for k in 0..n.min(3) {
            let e = if n == 1 { size } else { self.o(op::COMPOSITE_EXTRACT, i, &[size, k]) };
            words[k as usize] = self.bitcast(u, e);
        }
        words[3] = if lodded {
            let l = self.mem_image_op(op::IMAGE_QUERY_LEVELS, i, &[h]);
            self.bitcast(u, l)
        } else {
            self.uc(1)
        };
        let v4 = self.s.uvec(4);
        let all = self.o(op::COMPOSITE_CONSTRUCT, v4, &words);
        let ty = m.result.ok_or_else(|| no("query without a result"))?;
        self.mem_texel_result(all, Texel::Uint, &Self::mem_channels(m.dmask), ty, false)
    }
}

/// The address parts of a sample or gather.
pub(super) struct SampleParts<'v> {
    pub(super) coords: &'v [ValueId],
    pub(super) offset: Option<ValueId>,
    pub(super) bias: Option<ValueId>,
    pub(super) compare: Option<ValueId>,
    pub(super) lod: Option<ValueId>,
    pub(super) gradients: &'v [ValueId],
    pub(super) kind: SampleKind,
    pub(super) mode: LodMode,
    pub(super) clamp: bool,
    pub(super) gather: bool,
}
