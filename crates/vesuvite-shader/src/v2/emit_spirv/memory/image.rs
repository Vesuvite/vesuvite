use super::records::RecordOf;
use super::*;

pub(super) fn host_texel(t: HostTexel) -> Texel {
    match t {
        HostTexel::Float => Texel::Float,
        HostTexel::Uint => Texel::Uint,
        HostTexel::Sint => Texel::Sint,
    }
}

fn texel_of(comp: CompType) -> Texel {
    match comp {
        CompType::Uint => Texel::Uint,
        CompType::Sint => Texel::Sint,
        CompType::Float | CompType::Unorm | CompType::Snorm => Texel::Float,
    }
}

pub(super) fn access_texel(m: &MemAccess) -> Option<Texel> {
    if m.op == MemOp::Image(ImageOp::GetResinfo) {
        return None;
    }
    Some(texel_of(m.view?.comp))
}

pub(super) fn texel_join(a: Texel, b: Texel) -> Texel {
    let rank = |t: Texel| match t {
        Texel::Uint => 0,
        Texel::Sint => 1,
        Texel::Float => 2,
    };
    if rank(b) > rank(a) { b } else { a }
}

pub(super) fn spv_dim(dim: ImageDim) -> u32 {
    match dim {
        ImageDim::D1 => 0,
        ImageDim::D2 => 1,
        ImageDim::D3 => 2,
        ImageDim::Cube => 3,
    }
}

pub(super) const DIM_BUFFER: u32 = 5;

pub(super) fn spatial(dim: u32) -> u32 {
    match dim {
        0 | DIM_BUFFER => 1,
        2 | 3 => 3,
        _ => 2,
    }
}

#[derive(Clone, Copy)]
pub(super) enum ImageSource {
    Handle { h: u32, uniform: bool },
    Slot(u32),
}

impl Ctx<'_> {
    fn mem_texel_for_access(&self, m: &MemAccess) -> R<Texel> {
        let own = access_texel(m);
        let Some(group) = self.mem_view_group(m)? else {
            return Ok(own.unwrap_or(Texel::Float));
        };
        let meta = &self.plan.host().mem_meta;
        if meta.half_views.contains(&group) {
            return Ok(Texel::Uint);
        }
        Ok(match (meta.view_texels.get(&group).copied().map(host_texel), own) {
            (Some(g), Some(o)) => texel_join(g, o),
            (Some(g), None) => g,
            (None, Some(o)) => o,
            (None, None) => Texel::Float,
        })
    }

    fn mem_desc_origin(&self, d: ValueId) -> R<Option<OriginKey>> {
        Ok(match self.value(d).op {
            Op::Host(HostOp::BindHandle { slot, .. } | HostOp::SlotDesc { slot, .. }) => match self.record_of_slot(slot)? {
                RecordOf::Entry { table, .. } => Some(OriginKey::Table { slot: table }),
                RecordOf::Pick { .. } => Some(OriginKey::Heap),
                RecordOf::Join => None,
            },
            Op::Descriptor(ResourceProvenance::Table { slot, .. }) => Some(OriginKey::Table { slot }),
            Op::Descriptor(ResourceProvenance::Heap { .. }) => Some(OriginKey::Heap),
            _ => None,
        })
    }

    fn mem_note_half_access(&mut self, m: &MemAccess) -> R<()> {
        let origin = match (m.view, m.descriptor) {
            (Some(view), _) => Some(view.origin),
            (None, Some(d)) => self.mem_desc_origin(d)?,
            (None, None) => None,
        };
        let Some(OriginKey::Table { slot }) = origin else { return Ok(()) };
        let Some(entry) = m.descriptor.map_or(Ok(None), |d| self.mem_const_entry(d))? else { return Ok(()) };
        if self.plan.host().mem_meta.half_views.contains(&(OriginKey::Table { slot }, Some(entry))) {
            self.mem.half_views.insert((slot, entry * TABLE_ENTRY_DWORDS));
            self.mem.half_accesses += 1;
        }
        Ok(())
    }

    fn mem_view_group(&self, m: &MemAccess) -> R<Option<ViewGroup>> {
        if matches!(m.op, MemOp::Atomic { .. } | MemOp::Bvh) || !matches!(m.space, MemSpace::Image | MemSpace::Buffer) {
            return Ok(None);
        }
        let Some(view) = m.view else { return Ok(None) };
        Ok(Some((view.origin, m.descriptor.map_or(Ok(None), |d| self.mem_const_entry(d))?)))
    }

    /// The literal entry `d` shows; `None` for one worked out by the shader or chosen by a join.
    pub(super) fn mem_const_entry(&self, d: ValueId) -> R<Option<u32>> {
        Ok(match self.value(d).op {
            Op::Host(HostOp::BindHandle { slot, .. } | HostOp::SlotDesc { slot, .. }) => match self.record_of_slot(slot)? {
                RecordOf::Entry { entry, .. } => Some(u32::from(entry)),
                RecordOf::Pick { index } => self.literal_pick(index),
                RecordOf::Join => None,
            },
            Op::Descriptor(ResourceProvenance::Table { index, .. } | ResourceProvenance::Heap { index, .. }) => self.mem_literal(index),
            _ => None,
        })
    }

    pub(super) fn mem_literal(&self, index: ValueId) -> Option<u32> {
        match self.value(index).op {
            Op::Bits(k) => u32::try_from(k).ok(),
            _ => None,
        }
    }

    pub(super) fn mem_texel_ty(&mut self, t: Texel) -> u32 {
        match t {
            Texel::Float => self.s.f32(),
            Texel::Uint => self.s.u32(),
            Texel::Sint => self.s.i32(),
        }
    }

    pub(super) fn mem_storage_view(&self, m: &MemAccess, d: ValueId) -> bool {
        let writes = matches!(m.op, MemOp::Atomic { .. } | MemOp::Store | MemOp::Image(ImageOp::Store { .. }));
        writes
            || m.view.is_some_and(|k| matches!(k.role, AccessRole::Write | AccessRole::Atomic))
            || self.mem_resource_of(d) == Some(ResourceType::Uav)
            || (matches!(self.value(d).op, Op::Host(HostOp::SlotDesc { .. }))
                && !self.desc_flags(d).contains(DescFlags::READ_ONLY))
    }

    pub(super) fn mem_image_handle(&mut self, key: VarKey, slot: u32) -> u32 {
        let VarKey::Image {
            dim,
            arrayed,
            ms,
            texel,
            storage: st,
            depth,
        } = key
        else {
            unreachable!()
        };
        let sampled = self.mem_texel_ty(texel);
        let img = self.s.ty(TypeKey::Image {
            sampled,
            dim,
            arrayed,
            ms,
            storage: st,
            depth,
        });
        match (dim, st) {
            (DIM_BUFFER, false) => {
                self.s.cap(cap::SAMPLED_BUFFER);
                self.s.cap(cap::UNIFORM_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING);
            }
            (DIM_BUFFER, true) => {
                self.s.cap(cap::IMAGE_BUFFER);
                self.s.cap(cap::STORAGE_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING);
            }
            (_, false) => self.s.cap(cap::SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING),
            (_, true) => self.s.cap(cap::STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING),
        }
        self.mem_image_shape_caps(dim, st, arrayed, ms);
        let binding = match (dim, st) {
            (DIM_BUFFER, false) => BIND_UNIFORM_TEXEL,
            (DIM_BUFFER, true) => BIND_STORAGE_TEXEL,
            (_, false) => BIND_SAMPLED_IMAGE,
            (_, true) => BIND_STORAGE_IMAGE,
        };
        let var = self.mem_set0(key, img, storage::UNIFORM_CONSTANT, binding);
        let p = self.s.ptr(storage::UNIFORM_CONSTANT, img);
        let chain = self.o(op::ACCESS_CHAIN, p, &[var, slot]);
        self.mem_non_uniform(chain, slot);
        let h = self.o(op::LOAD, img, &[chain]);
        self.mem_non_uniform(h, slot)
    }

    pub(super) fn mem_image_shape_caps(&mut self, dim: u32, storage: bool, arrayed: bool, ms: bool) {
        match (dim, storage, arrayed, ms) {
            (0, false, ..) => self.s.cap(cap::SAMPLED_1D),
            (0, true, ..) => self.s.cap(cap::IMAGE_1D),
            (3, false, true, _) => self.s.cap(x::SAMPLED_CUBE_ARRAY),
            (3, true, true, _) => self.s.cap(x::IMAGE_CUBE_ARRAY),
            (_, true, true, true) => self.s.cap(x::IMAGE_MS_ARRAY),
            (_, true, _, true) => self.s.cap(cap::STORAGE_IMAGE_MULTISAMPLE),
            _ => {}
        }
    }

    pub(super) fn mem_sampler_handle(&mut self, slot: u32) -> u32 {
        let t = self.s.ty(TypeKey::Sampler);
        let var = self.mem_set0(VarKey::Sampler, t, storage::UNIFORM_CONSTANT, BIND_SAMPLER);
        let p = self.s.ptr(storage::UNIFORM_CONSTANT, t);
        let chain = self.o(op::ACCESS_CHAIN, p, &[var, slot]);
        self.mem_non_uniform(chain, slot);
        let h = self.o(op::LOAD, t, &[chain]);
        self.mem_non_uniform(h, slot)
    }

    pub(super) fn mem_slot_of(&mut self, d: ValueId) -> R<u32> {
        if let Op::Host(HostOp::BindHandle { slot, .. } | HostOp::SlotDesc { slot, .. }) = self.value(d).op {
            let s = self.val(slot);
            if self.desc_flags(slot).contains(DescFlags::UNIFORM_SLOT)
                || self.desc_flags(d).contains(DescFlags::UNIFORM_SLOT)
            {
                self.mem.uniform_slots.insert(s);
            }
            return Ok(s);
        }
        Err(no("unlowered descriptor slot in emit_spirv"))
    }

    pub(super) fn mem_texel_result(&mut self, texel: u32, t: Texel, channels: &[u32], ty: Ty, d16: bool) -> R<u32> {
        let ct = self.mem_texel_ty(t);
        let mut words = Vec::new();
        for &ch in channels {
            let x = self.o(op::COMPOSITE_EXTRACT, ct, &[texel, ch]);
            let w = match (t, d16) {
                (Texel::Float, true) => self.mem_half_bits(x)?,
                (Texel::Float, false) | (Texel::Sint, _) => {
                    let u = self.s.u32();
                    self.bitcast(u, x)
                }
                (Texel::Uint, _) => x,
            };
            words.push(w);
        }
        match ty {
            Ty::S(_) => self.from_bits32(words[0], ty),
            Ty::V(s, n) if usize::from(n) == words.len() => {
                let rt = self.repr(ty)?;
                let mut parts = Vec::new();
                for w in words {
                    parts.push(self.from_bits32(w, Ty::S(s))?);
                }
                Ok(self.composite_construct_opt(rt, parts, self.mem.active_extract_only && !self.mem.in_phi_merge))
            }
            _ => Err(no("texel result shape")),
        }
    }

    pub(super) fn mem_half_bits(&mut self, f: u32) -> R<u32> {
        // Integer-only even with native f16: NV folds an OpFConvert round trip, so no float RTZ step-down survives.
        self.call(HelperKey::F2H { rtz: true }, &[f])
    }

    pub(in crate::v2::emit_spirv) fn mem_half_value(&mut self, w: u32) -> u32 {
        let ft = self.s.f32();
        let v2 = self.s.vec(ft, 2);
        let pair = self.g(x::UNPACK_HALF_2X16, v2, &[w]);
        self.o(op::COMPOSITE_EXTRACT, ft, &[pair, 0])
    }

    pub(super) fn mem_channels(dmask: u8) -> Vec<u32> {
        let c: Vec<u32> = (0..4).filter(|i| dmask >> i & 1 != 0).collect();
        if c.is_empty() { vec![0] } else { c }
    }

    fn mem_texel_from_data(&mut self, words: &[u32], t: Texel, dmask: u8, d16: bool) -> R<u32> {
        let ct = self.mem_texel_ty(t);
        let zero = self.s.null(ct);
        let mut lanes = [zero; 4];
        let sh = self.uc(16);
        for (i, ch) in Self::mem_channels(dmask).into_iter().enumerate() {
            let w = if d16 {
                let word = *words.get(i / 2).ok_or_else(|| no("image store data"))?;
                if i % 2 == 1 { self.uop(op::SHIFT_RIGHT_LOGICAL, word, sh) } else { word }
            } else {
                *words.get(i).ok_or_else(|| no("image store data"))?
            };
            lanes[ch as usize] = match (t, d16) {
                (Texel::Float, true) => self.mem_half_value(w),
                (Texel::Float, false) => self.bitcast(ct, w),
                (Texel::Sint, true) => {
                    let s = self.sext(w, 16);
                    self.bitcast(ct, s)
                }
                (Texel::Sint, false) => self.bitcast(ct, w),
                (Texel::Uint, true) => {
                    let m = self.uc(0xffff);
                    self.uop(op::BITWISE_AND, w, m)
                }
                (Texel::Uint, false) => w,
            };
        }
        let v4 = self.s.vec(ct, 4);
        Ok(self.o(op::COMPOSITE_CONSTRUCT, v4, &lanes))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_typed_buffer(
        &mut self,
        m: &MemAccess,
        d: ValueId,
        index: Option<ValueId>,
        offset: Option<ValueId>,
        soffset: Option<ValueId>,
        constant: i32,
    ) -> R<Option<u32>> {
        if offset.is_some() || soffset.is_some() || constant != 0 {
            return Err(no("typed buffer access with a byte offset"));
        }
        self.mem_note_half_access(m)?;
        let (h, t, st) = match self.value(d).op {
            Op::Host(HostOp::BindHandle { key: HandleKey::TypedBuffer { texel, storage }, .. }) => {
                (self.val(d), host_texel(texel), storage)
            }
            _ => return Err(no("unlowered typed buffer descriptor in emit_spirv")),
        };
        let element = match index {
            Some(i) => self.val(i),
            None => self.uc(0),
        };
        let ct = self.mem_texel_ty(t);
        let v4 = self.s.vec(ct, 4);
        let d16 = m.flags.d16;
        match m.op {
            MemOp::Load => {
                let ty = m.result.ok_or_else(|| no("load without a result"))?;
                let n = match ty {
                    Ty::V(_, n) => n,
                    _ => 1,
                };
                let texel = if st {
                    self.mem_image_op(op::IMAGE_READ, v4, &[h, element])
                } else {
                    self.mem_image_op(op::IMAGE_FETCH, v4, &[h, element])
                };
                let ch: Vec<u32> = (0..u32::from(n)).collect();
                Ok(Some(self.mem_texel_result(texel, t, &ch, ty, d16)?))
            }
            MemOp::Store => {
                let &[x] = m.data.as_slice() else {
                    return Err(no("store without one data value"));
                };
                let xt = self.value(x).ty;
                let xv = self.val(x);
                let words = self.mem_to_words(xv, xt)?;
                let n = match xt {
                    Ty::V(_, n) => n,
                    _ => 1,
                };
                let dmask = (1u8 << n) - 1;
                let texel = self.mem_texel_from_data(&words, t, dmask, d16)?;
                self.mem_image_write(&[h, element, texel]);
                Ok(None)
            }
            _ => Err(no("atomic on a typed buffer view")),
        }
    }

    pub(super) fn emit_image(&mut self, m: &MemAccess) -> R<Option<u32>> {
        let d = m.descriptor.ok_or_else(|| no("image access without a descriptor"))?;
        let Ty::Desc(kind) = self.value(d).ty else {
            return Err(no("image descriptor type"));
        };
        let shape = match kind {
            DescKind::Image(s) => s,
            DescKind::TypedBuffer => ImageShape {
                dim: ImageDim::D1,
                arrayed: false,
                msaa: false,
            },
            _ => return Err(no("image access through a non-image descriptor")),
        };
        if m.flags.tfe || m.flags.lwe {
            return Err(no("image residency status"));
        }
        let dim = if kind == DescKind::TypedBuffer { DIM_BUFFER } else { spv_dim(shape.dim) };
        let Address::Image {
            coords,
            offset,
            bias,
            compare,
            lod,
            gradients,
        } = &m.address
        else {
            return Err(no("image access without image coordinates"));
        };
        let (src, t, st, depth) = match self.value(d).op {
            Op::Host(HostOp::BindHandle { key, .. }) => {
                let h = self.val(d);
                let uniform = self.desc_flags(d).contains(DescFlags::UNIFORM_SLOT)
                    || !self.mem.non_uniform.contains(&h);
                let (t, st, depth) = match key {
                    HandleKey::Image { texel, storage, depth, .. } => (host_texel(texel), storage, depth),
                    HandleKey::TypedBuffer { texel, storage } => (host_texel(texel), storage, false),
                    HandleKey::Sampler => return Err(no("image access through a sampler handle")),
                };
                (ImageSource::Handle { h, uniform }, t, st, depth)
            }
            Op::Host(HostOp::SlotDesc { .. }) => {
                let slot = self.mem_slot_of(d)?;
                let t = self.mem_texel_for_access(m)?;
                let st = self.mem_storage_view(m, d);
                (ImageSource::Slot(slot), t, st, false)
            }
            _ => return Err(no("unlowered image descriptor in emit_spirv")),
        };
        let key = VarKey::Image {
            dim,
            arrayed: shape.arrayed,
            ms: shape.msaa,
            texel: t,
            storage: st,
            depth,
        };
        match m.op {
            MemOp::Image(ImageOp::Sample { kind: sk, lod: lm, clamp })
            | MemOp::Image(ImageOp::Gather4 { kind: sk, lod: lm, clamp }) => {
                let gather = matches!(m.op, MemOp::Image(ImageOp::Gather4 { .. }));
                let parts = SampleParts {
                    coords,
                    offset: *offset,
                    bias: *bias,
                    compare: *compare,
                    lod: *lod,
                    gradients,
                    kind: sk,
                    mode: lm,
                    clamp,
                    gather,
                };
                self.emit_sample(m, key, src, parts).map(Some)
            }
            MemOp::Image(ImageOp::GetLod) => {
                if !self.mem_derivatives() {
                    return Err(no("LOD query outside a pixel shader or certified compute derivative group"));
                }
                let (si, _) = self.mem_sampled_image(m, key, src)?;
                // `OpImageQueryLod` takes no array layer, so a cube array queries by direction alone.
                let c = if dim == 3 {
                    self.mem_cube_coords(coords, false, &[])?.0
                } else {
                    self.mem_float_coords(coords, m.flags.a16)?
                };
                let f = self.s.f32();
                let v2 = self.s.vec(f, 2);
                self.s.cap(cap::IMAGE_QUERY);
                let q = self.mem_image_op(op::IMAGE_QUERY_LOD, v2, &[si, c]);
                let z = self.s.fc(0.0);
                let v4 = self.s.vec(f, 4);
                let x0 = self.o(op::COMPOSITE_EXTRACT, f, &[q, 0]);
                let x1 = self.o(op::COMPOSITE_EXTRACT, f, &[q, 1]);
                let full = self.o(op::COMPOSITE_CONSTRUCT, v4, &[x0, x1, z, z]);
                let ty = m.result.ok_or_else(|| no("query without a result"))?;
                self.mem_texel_result(full, Texel::Float, &Self::mem_channels(m.dmask), ty, m.flags.d16)
                    .map(Some)
            }
            MemOp::Image(ImageOp::GetResinfo) => self.emit_resinfo(m, key, src, *lod).map(Some),
            MemOp::Image(ImageOp::Load { mip }) => {
                if st && self.desc_flags(d).contains(DescFlags::ATOMIC64_IMG) {
                    if mip || !self.mem_is_wide_image_rw(m, d) {
                        return Err(no("64-bit image atomic on a view also accessed at 32 bits"));
                    }
                    let slot = match src {
                        ImageSource::Slot(slot) => slot,
                        ImageSource::Handle { .. } => self.mem_slot_of(d)?,
                    };
                    let (c, sample) = self.mem_int_coords(coords, shape.msaa, m.flags.a16)?;
                    let p = self.mem_texel_pointer(dim, shape.arrayed, false, true, slot, c, sample);
                    let u64t = self.mem_u64t();
                    let sc = self.uc(SCOPE_DEVICE);
                    let relaxed = self.uc(0);
                    let v64 = self.mem_atomic_op(op::ATOMIC_LOAD, u64t, &[p, sc, relaxed]);
                    let ty = m.result.ok_or_else(|| no("load without a result"))?;
                    return Ok(Some(match ty {
                        Ty::S(Scalar::U64) => v64,
                        Ty::S(Scalar::F64) => {
                            let f64t = self.s.f64();
                            self.bitcast(f64t, v64)
                        }
                        _ => {
                            let u = self.s.u32();
                            let sh = self.mem_u64c(32);
                            let lo = self.o(op::U_CONVERT, u, &[v64]);
                            let hi64 = self.o(op::SHIFT_RIGHT_LOGICAL, u64t, &[v64, sh]);
                            let hi = self.o(op::U_CONVERT, u, &[hi64]);
                            self.mem_from_words(&[lo, hi], ty)?
                        }
                    }));
                }
                let h = match src {
                    ImageSource::Handle { h, .. } => h,
                    ImageSource::Slot(slot) => self.mem_image_handle(key, slot),
                };
                let (c, sample) = self.mem_int_coords(coords, shape.msaa, m.flags.a16)?;
                let ct = self.mem_texel_ty(t);
                let v4 = self.s.vec(ct, 4);
                let texel = if st {
                    if mip {
                        return Err(no("mip-level load from a storage view"));
                    }
                    let mut a = vec![h, c];
                    if let Some(s) = sample {
                        a.extend([IO_SAMPLE, s]);
                    }
                    self.mem_image_op(op::IMAGE_READ, v4, &a)
                } else {
                    if dim == 3 {
                        return Err(no("texel fetch from a cube view"));
                    }
                    let mut a = vec![h, c];
                    if let Some(s) = sample {
                        a.extend([IO_SAMPLE, s]);
                    } else if dim != DIM_BUFFER {
                        let l = match (mip, lod) {
                            (true, Some(l)) => self.val(*l),
                            _ => self.uc(0),
                        };
                        let i = self.s.i32();
                        let li = self.bitcast(i, l);
                        a.extend([IO_LOD, li]);
                    }
                    self.mem_image_op(op::IMAGE_FETCH, v4, &a)
                };
                let ty = m.result.ok_or_else(|| no("load without a result"))?;
                self.mem_texel_result(texel, t, &Self::mem_channels(m.dmask), ty, m.flags.d16)
                    .map(Some)
            }
            MemOp::Image(ImageOp::Store { mip }) => {
                if mip {
                    return Err(no("mip-level store"));
                }
                if st && self.desc_flags(d).contains(DescFlags::ATOMIC64_IMG) {
                    if !self.mem_is_wide_image_rw(m, d) {
                        return Err(no("64-bit image atomic on a view also accessed at 32 bits"));
                    }
                    let slot = match src {
                        ImageSource::Slot(slot) => slot,
                        ImageSource::Handle { .. } => self.mem_slot_of(d)?,
                    };
                    let &[x] = m.data.as_slice() else {
                        return Err(no("image store data"));
                    };
                    let xt = self.value(x).ty;
                    let xv = self.val(x);
                    let u64t = self.mem_u64t();
                    let v64 = match xt {
                        Ty::S(Scalar::U64) => xv,
                        Ty::S(Scalar::F64) => self.bitcast(u64t, xv),
                        _ => {
                            let words = self.mem_to_words(xv, xt)?;
                            let [lo, hi] = words.as_slice() else {
                                return Err(no("64-bit image store expects two dwords"));
                            };
                            let lo64 = self.o(op::U_CONVERT, u64t, &[*lo]);
                            let hi64 = self.o(op::U_CONVERT, u64t, &[*hi]);
                            let sh = self.mem_u64c(32);
                            let hi_sh = self.o(op::SHIFT_LEFT_LOGICAL, u64t, &[hi64, sh]);
                            self.o(op::BITWISE_OR, u64t, &[lo64, hi_sh])
                        }
                    };
                    let (c, sample) = self.mem_int_coords(coords, shape.msaa, m.flags.a16)?;
                    let p = self.mem_texel_pointer(dim, shape.arrayed, false, true, slot, c, sample);
                    let sc = self.uc(SCOPE_DEVICE);
                    let relaxed = self.uc(0);
                    self.f.raw(op::ATOMIC_STORE, &[p, sc, relaxed, v64]);
                    self.mem.atomic.get_or_insert((op::ATOMIC_STORE, p, v64));
                    return Ok(None);
                }
                let &[x] = m.data.as_slice() else {
                    return Err(no("image store data"));
                };
                let xt = self.value(x).ty;
                let xv = self.val(x);
                let words = self.mem_to_words(xv, xt)?;
                let texel = self.mem_texel_from_data(&words, t, m.dmask, m.flags.d16)?;
                let h = match src {
                    ImageSource::Handle { h, .. } => h,
                    ImageSource::Slot(slot) => self.mem_image_handle(key, slot),
                };
                let (c, sample) = self.mem_int_coords(coords, shape.msaa, m.flags.a16)?;
                let mut a = vec![h, c, texel];
                if let Some(s) = sample {
                    a.extend([IO_SAMPLE, s]);
                }
                self.mem_image_write(&a);
                Ok(None)
            }
            MemOp::Atomic { op: aop, .. } => {
                let slot = match src {
                    ImageSource::Slot(slot) => slot,
                    ImageSource::Handle { .. } => self.mem_slot_of(d)?,
                };
                let signed = t == Texel::Sint;
                let wide = self.mem_data_ty(m).and_then(Ty::bits) == Some(64);
                let (c, sample) = self.mem_int_coords(coords, shape.msaa, m.flags.a16)?;
                let p = self.mem_texel_pointer(dim, shape.arrayed, signed, wide, slot, c, sample);
                if wide {
                    return self.mem_atomic64_at(m, p).map(Some);
                }
                self.emit_atomic(p, SCOPE_DEVICE, aop, m, signed).map(Some)
            }
            _ => Err(no("image operation")),
        }
    }
}
