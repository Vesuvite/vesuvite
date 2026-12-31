use super::*;

pub(super) fn static_sampler(w: [u32; 4], compare: bool) -> Sampler {
    let bits = |word: u32, at: u32, n: u32| word >> at & ((1 << n) - 1);
    let address = |m: u32| [1, 2, 3, 5, 3, 5, 4, 5][m as usize];
    let (mag, min) = (bits(w[2], 20, 2), bits(w[2], 22, 2));
    let reduction = match bits(w[0], 29, 2) {
        1 => 2,
        2 => 3,
        _ => 0,
    } << 7;
    let lod = SamplerLod::of(w);
    let filter = if mag >= 2 || min >= 2 {
        0x55
    } else {
        (min & 1) << 4 | (mag & 1) << 2 | u32::from(lod.mip == MipFilter::Linear)
    };
    Sampler {
        filter: filter | if compare { FILTER_COMPARISON } else { reduction },
        address: [0, 3, 6].map(|at| address(bits(w[0], at, 3))),
        mip_lod_bias: lod.bias,
        max_anisotropy: 1 << bits(w[0], 9, 3).min(4),
        comparison: bits(w[0], 12, 3) + 1,
        border: bits(w[3], 30, 2) % 3,
        min_lod: lod.min,
        max_lod: lod.max,
    }
}

impl Ctx<'_> {
    pub(in crate::v2::emit_spirv) fn mem_handle_ty(&mut self, key: HandleKey) -> u32 {
        match key {
            HandleKey::Image { dim, arrayed, msaa, depth, texel, storage } => {
                let sampled = self.mem_texel_ty(host_texel(texel));
                self.s.ty(TypeKey::Image {
                    sampled,
                    dim: spv_dim(dim),
                    arrayed,
                    ms: msaa,
                    storage,
                    depth,
                })
            }
            HandleKey::TypedBuffer { texel, storage } => {
                let sampled = self.mem_texel_ty(host_texel(texel));
                self.s.ty(TypeKey::Image {
                    sampled,
                    dim: DIM_BUFFER,
                    arrayed: false,
                    ms: false,
                    storage,
                    depth: false,
                })
            }
            HandleKey::Sampler => self.s.ty(TypeKey::Sampler),
        }
    }

    pub(in crate::v2::emit_spirv) fn mem_host_op(&mut self, v: ValueId, op: HostOp) -> R<u32> {
        let at = self.offset(v);
        match op {
            HostOp::SamplerHeapSlot { index } => {
                let k = self.val(index);
                let res = self.mem_sampler_heap_slot(k);
                if self.desc_flags(v).contains(DescFlags::UNIFORM_SLOT) {
                    self.mem.uniform_slots.insert(res);
                }
                Ok(res)
            }
            HostOp::BufferLen { slot, ro } => {
                let s = self.val(slot);
                if self.desc_flags(slot).contains(DescFlags::UNIFORM_SLOT) {
                    self.mem.uniform_slots.insert(s);
                }
                let (var, block) = self.mem_ssbo_for_len(ro);
                Ok(self.mem_ssbo_len(var, block, s))
            }
            HostOp::BindHandle { slot, key } => {
                if key != HandleKey::Sampler {
                    self.record_of_slot(slot).map_err(|e| located(e, at))?;
                }
                let s = self.val(slot);
                if self.desc_flags(slot).contains(DescFlags::UNIFORM_SLOT)
                    || self.desc_flags(v).contains(DescFlags::UNIFORM_SLOT)
                {
                    self.mem.uniform_slots.insert(s);
                }
                Ok(match key {
                    HandleKey::Image { dim, arrayed, msaa, depth, texel, storage } => self.mem_image_handle(
                        VarKey::Image {
                            dim: spv_dim(dim),
                            arrayed,
                            ms: msaa,
                            texel: host_texel(texel),
                            storage,
                            depth,
                        },
                        s,
                    ),
                    HandleKey::TypedBuffer { texel, storage } => self.mem_image_handle(
                        VarKey::Image {
                            dim: DIM_BUFFER,
                            arrayed: false,
                            ms: false,
                            texel: host_texel(texel),
                            storage,
                            depth: false,
                        },
                        s,
                    ),
                    HandleKey::Sampler => self.mem_sampler_handle(s),
                })
            }
            HostOp::ImageExtent { image, level } => {
                self.s.cap(cap::IMAGE_QUERY);
                let (h, l) = (self.val(image), self.val(level));
                let ty = self.value_ty(v)?;
                Ok(self.o(op::IMAGE_QUERY_SIZE_LOD, ty, &[h, l]))
            }
            HostOp::ImageLevels { image } => {
                self.s.cap(cap::IMAGE_QUERY);
                let (u, h) = (self.s.u32(), self.val(image));
                Ok(self.o(op::IMAGE_QUERY_LEVELS, u, &[h]))
            }
            HostOp::RecordCount { bytes, stride } => {
                let (u, bytes, stride, one) = (self.s.u32(), self.val(bytes), self.val(stride), self.uc(1));
                let unit = self.g(glsl::U_MAX, u, &[stride, one]);
                Ok(self.uop(op::U_DIV, bytes, unit))
            }
            HostOp::SlotDesc { slot, .. } => {
                let s = self.val(slot);
                if self.desc_flags(slot).contains(DescFlags::UNIFORM_SLOT)
                    || self.desc_flags(v).contains(DescFlags::UNIFORM_SLOT)
                {
                    self.mem.uniform_slots.insert(s);
                }
                Ok(s)
            }
            HostOp::PushWord { .. } | HostOp::HostBlockAddress { .. } | HostOp::TableWord { .. } | HostOp::HeapWord { .. } => {
                let word = self.record_op(op).map_err(|e| located(e, at))?;
                if self.desc_flags(v).contains(DescFlags::UNIFORM_SLOT) {
                    self.mem.uniform_slots.insert(word);
                }
                Ok(word)
            }
            _ => Err(refuse_at(at, "non-memory host op")),
        }
    }

    pub(in crate::v2::emit_spirv) fn descriptor(
        &mut self,
        v: ValueId,
        p: &ResourceProvenance,
    ) -> R<u32> {
        let at = self.offset(v);
        match (p, self.desc_repr(v)) {
            (ResourceProvenance::ImmediateSampler(_), Some(DescRepr::Slot)) => {
                if self.mem_only_sampler_operand(v) {
                    Ok(self.uc(0))
                } else {
                    Err(refuse_at(at, "immediate sampler read other than as a sampler operand"))
                }
            }
            (
                ResourceProvenance::Root { .. }
                | ResourceProvenance::Table { .. }
                | ResourceProvenance::Heap { .. },
                _,
            ) => Err(refuse_at(at, "unlowered descriptor in emit_spirv")),
            _ => Err(refuse_at(at, "descriptor representation")),
        }
    }

    fn mem_only_sampler_operand(&self, v: ValueId) -> bool {
        let m = self.m;
        let readers = self.sampler_readers.get_or_init(|| {
            let mut readers: FxMap<ValueId, Vec<ValueId>> = FxMap::default();
            for (i, x) in m.values.iter().enumerate() {
                x.op.for_each_operand(|o| {
                    if m.values[o.index()].ty == Ty::Desc(DescKind::Sampler) {
                        readers.entry(o).or_default().push(ValueId(i as u32));
                    }
                });
            }
            readers
        });
        let mut seen = vec![v];
        let mut work = vec![v];
        while let Some(d) = work.pop() {
            for &x in readers.get(&d).into_iter().flatten() {
                let ok = match &m.values[x.index()].op {
                    op @ Op::Mem(a) if a.sampler == Some(d) => op.operands().filter(|&o| o == d).count() == 1,
                    Op::DescriptorPhi(_) if m.immediate_sampler_words(x).is_some() => {
                        if !seen.contains(&x) {
                            seen.push(x);
                            work.push(x);
                        }
                        true
                    }
                    _ => false,
                };
                if !ok {
                    return false;
                }
            }
        }
        true
    }

    pub(super) fn mem_static_sampler(&mut self, words: [u32; 4], compare: bool) -> R<u32> {
        if let Some(&(.., var)) = self.mem.statics.iter().find(|s| s.0 == words && s.1 == compare) {
            return Ok(var);
        }
        if compare && words[0] >> 29 & 3 != 0 {
            return Err(no("comparison through a min/max reduction sampler"));
        }
        let border = words[0] & 0x1ff;
        let borders = [0, 3, 6].iter().any(|at| border >> at & 7 == 6);
        if borders && words[3] >> 30 == 3 {
            return Err(no("custom sampler border colour"));
        }
        let t = self.s.ty(TypeKey::Sampler);
        let var = self.s.global(storage::UNIFORM_CONSTANT, t);
        let set = if self.m.stage == crate::HwStage::Ps { SET_SAMPLERS_PS } else { SET_SAMPLERS_STAGE0 };
        let binding = self.mem.statics.len() as u32;
        self.s.decorate(var, dec::DESCRIPTOR_SET, &[set]);
        self.s.decorate(var, dec::BINDING, &[binding]);
        self.mem.statics.push((words, compare, var));
        Ok(var)
    }

    fn mem_sampler_heap_slot(&mut self, i: u32) -> u32 {
        let last = self.uc(SAMPLER_HEAP_LAST);
        let inside = self.icmp(op::U_LESS_THAN_EQUAL, i, last);
        let (u, zero) = (self.s.u32(), self.uc(0));
        self.sel(u, inside, i, zero)
    }

    pub(super) fn mem_resource_of(&self, v: ValueId) -> Option<ResourceType> {
        let mut seen = vec![v];
        let mut work = vec![v];
        while let Some(d) = work.pop() {
            match &self.value(d).op {
                Op::Descriptor(
                    ResourceProvenance::Root { kind, .. }
                    | ResourceProvenance::Table { kind, .. }
                    | ResourceProvenance::Heap { kind, .. },
                ) => return Some(*kind),
                Op::Descriptor(ResourceProvenance::ImmediateSampler(_)) => {
                    return Some(ResourceType::Sampler);
                }
                Op::Host(HostOp::SlotDesc { slot: b, .. }) => {
                    if !seen.contains(b) {
                        seen.push(*b);
                        work.push(*b);
                    }
                }
                Op::Select { yes, no, .. } => work.extend([*yes, *no]),
                Op::DescriptorPhi(arms) => {
                    for (_, a) in arms {
                        if let DescriptorArm::Bound(b) = a
                            && !seen.contains(b)
                        {
                            seen.push(*b);
                            work.push(*b);
                        }
                    }
                }
                _ => {}
            }
        }
        None
    }
}
