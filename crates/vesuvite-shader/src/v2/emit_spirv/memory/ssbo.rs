use super::*;

impl VarKey {
    /// The variable's view can write memory, so it may alias what another invocation reads or writes.
    fn writable(self) -> bool {
        match self {
            Self::Ssbo { view, .. } => view != SsboView::ReadOnly,
            Self::Sampler => false,
            Self::Image { storage, .. } => storage,
            Self::AtomicImage { .. } => true,
        }
    }

    /// The device memory its views name; none for a sampler.
    fn memory(self) -> Memories {
        match self {
            Self::Ssbo { .. } => Memories::BUFFERS,
            Self::Sampler => Memories::NONE,
            Self::Image { dim, .. } | Self::AtomicImage { dim, .. } if dim == DIM_BUFFER => Memories::BUFFERS,
            Self::Image { .. } | Self::AtomicImage { .. } => Memories::IMAGES,
        }
    }
}

impl Ctx<'_> {
    pub(super) fn mem_set0(&mut self, key: VarKey, elem: u32, class: u32, binding: u32) -> u32 {
        if let Some(&v) = self.mem.vars.get(&key) {
            return v;
        }
        self.s.cap(cap::RUNTIME_DESCRIPTOR_ARRAY);
        self.s.cap(cap::SHADER_NON_UNIFORM);
        let arr = self.s.ty(TypeKey::RuntimeArray(elem, None));
        let var = self.s.global(class, arr);
        self.s.decorate(var, dec::DESCRIPTOR_SET, &[0]);
        self.s.decorate(var, dec::BINDING, &[binding]);
        let relaxed = matches!(key, VarKey::Ssbo { view: SsboView::Relaxed, .. });
        let order = &self.plan.schedule().device_order;
        if key.writable() && order.coherent.holds(key.memory()) && !relaxed {
            self.s.decorate(var, dec::COHERENT, &[]);
        } else if key.writable() && order.aliased.holds(key.memory()) {
            self.s.decorate(var, dec::ALIASED, &[]);
        }
        self.mem.vars.insert(key, var);
        var
    }

    pub(super) fn mem_non_uniform(&mut self, id: u32, slot: u32) -> u32 {
        if !self.mem.uniform_slots.contains(&slot) && self.mem.non_uniform.insert(id) {
            self.s.decorate(id, dec::NON_UNIFORM, &[]);
        }
        id
    }

    fn mem_ssbo_var(&mut self, view: SsboView, float: bool, width: u32) -> (u32, u32) {
        let scalar = if float { self.s.f32() } else { self.s.u32() };
        let elem = if width == 1 { scalar } else { self.s.vec(scalar, width) };
        let rta = self.s.ty(TypeKey::RuntimeArray(elem, Some(4 * width)));
        let block = if view == SsboView::ReadOnly {
            self.s.ty(TypeKey::RoBlock(vec![rta]))
        } else {
            self.s.ty(TypeKey::Struct(vec![rta], true))
        };
        self.s.cap(cap::STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING);
        let key = VarKey::Ssbo { view, float, width: width as u8 };
        let is_new = !self.mem.vars.contains_key(&key);
        let var = self.mem_set0(key, block, storage::STORAGE_BUFFER, BIND_STORAGE_BUFFER);
        if is_new && view == SsboView::ReadOnly {
            self.s.decorate(var, dec::NON_WRITABLE, &[]);
        }
        // SPIR-V lets a consumer assume two undecorated variables never overlap, but F533 bindings may share memory.
        if is_new && view != SsboView::ReadOnly && self.mem_relaxed_views() {
            self.s.decorate(var, dec::ALIASED, &[]);
        }
        (var, block)
    }

    /// Whether some planned load reads a `Relaxed` view: only a write to show behind a barrier makes the `Shared` one dearer.
    pub(super) fn mem_relaxed_views(&mut self) -> bool {
        let plan = self.plan;
        *self.mem.relaxed_views.get_or_insert_with(|| {
            plan.schedule().device_order.coherent.holds(Memories::BUFFERS) && plan.host().mem_meta.mem_plan.values().any(|p| p.relaxed_view.is_some())
        })
    }

    pub(super) fn mem_ssbo(&mut self) -> (u32, u32) {
        self.mem_ssbo_var(SsboView::Shared, false, 1)
    }

    /// The variable an `OpArrayLength` names: it reads no memory, so it never needs the `Coherent` one.
    pub(super) fn mem_ssbo_for_len(&mut self, ro: bool) -> (u32, u32) {
        let view = match ro {
            true => SsboView::ReadOnly,
            false if self.mem_relaxed_views() => SsboView::Relaxed,
            false => SsboView::Shared,
        };
        self.mem_ssbo_var(view, false, 1)
    }

    pub(super) fn mem_ssbo_for_load(&mut self, float: bool, width: u32) -> (u32, u32) {
        let view = if self.mem.active_ssbo_ro || self.plan.host().mem_meta.read_only_buffers {
            SsboView::ReadOnly
        } else if self.mem.active_relaxed {
            SsboView::Relaxed
        } else {
            SsboView::Shared
        };
        self.mem_ssbo_var(view, float, width)
    }

    /// One load through the set-0 buffer view the active access takes.
    pub(super) fn mem_ssbo_load(&mut self, float: bool, width: u32, slot: u32, at: u32) -> (u32, u32) {
        let (var, _) = self.mem_ssbo_for_load(float, width);
        let scalar = if float { self.s.f32() } else { self.s.u32() };
        let ty = if width == 1 { scalar } else { self.s.vec(scalar, width) };
        let (zero, p) = (self.uc(0), self.s.ptr(storage::STORAGE_BUFFER, ty));
        let ptr = self.o(op::ACCESS_CHAIN, p, &[var, slot, zero, at]);
        let ptr = self.mem_non_uniform(ptr, slot);
        (ptr, self.o(op::LOAD, ty, &[ptr]))
    }

    pub(in crate::v2::emit_spirv) fn mem_loop_report(&mut self, slot: u32, at: u32, words: [u32; 4]) -> u32 {
        let (var, _) = self.mem_ssbo();
        let u = self.s.u32();
        let p = self.s.ptr(storage::STORAGE_BUFFER, u);
        let (slot, zero) = (self.uc(slot), self.uc(0));
        for (k, w) in (0u32..).zip(words) {
            let d = self.uc(at * 4 + k);
            let ptr = self.o(op::ACCESS_CHAIN, p, &[var, slot, zero, d]);
            let w = self.uc(w);
            self.f.raw(op::STORE, &[ptr, w]);
        }
        var
    }

    fn mem_word_in_view(&mut self, place: Place, k: u32) -> Option<(u32, Place)> {
        let Place::Ssbo { slot, dword, len, .. } = place else { return None };
        if k == 0 {
            return None;
        }
        let d = self.mem_addc(dword, k);
        Some((self.icmp(op::U_LESS_THAN, d, len), Place::Ssbo { slot, dword: d, len, redirect: None }))
    }

    pub(super) fn mem_ssbo_word_ok(&mut self, d: u32, len: u32, in_view: Option<u32>) -> u32 {
        let fits = self.mem_icmp(op::U_LESS_THAN, d, len);
        match in_view {
            Some(v) => self.mem_band(v, fits),
            None => fits,
        }
    }

    pub(super) fn mem_ssbo_len(&mut self, var: u32, block: u32, slot: u32) -> u32 {
        let sp = self.s.ptr(storage::STORAGE_BUFFER, block);
        let base = self.o(op::ACCESS_CHAIN, sp, &[var, slot]);
        let base = self.mem_non_uniform(base, slot);
        let u = self.s.u32();
        self.o(op::ARRAY_LENGTH, u, &[base, 0])
    }

    pub(super) fn mem_word_ptr(&mut self, place: Place, k: u32) -> u32 {
        let u = self.s.u32();
        match place {
            Place::Psb(addr) => {
                let a = if k == 0 {
                    addr
                } else {
                    let c = self.mem_u64c(u64::from(4 * k));
                    self.mem_add64(addr, c)
                };
                self.mem_psb_ptr(u, a)
            }
            Place::Ssbo { slot, dword, .. } | Place::Rba2 { slot, base: dword, .. } => {
                let (var, _) = self.mem_ssbo();
                let d = self.mem_addc(dword, k);
                let zero = self.uc(0);
                let p = self.s.ptr(storage::STORAGE_BUFFER, u);
                let id = self.o(op::ACCESS_CHAIN, p, &[var, slot, zero, d]);
                self.mem_non_uniform(id, slot)
            }
            Place::Lds { var, dword } => {
                let d = self.mem_addc(dword, k);
                let p = self.s.ptr(storage::WORKGROUP, u);
                self.o(op::ACCESS_CHAIN, p, &[var, d])
            }
            Place::Private { var, dword } => {
                let d = self.mem_addc(dword, k);
                let p = self.s.ptr(storage::FUNCTION, u);
                self.o(op::ACCESS_CHAIN, p, &[var, d])
            }
        }
    }

    fn mem_word_bounded(
        &mut self,
        place: Place,
        k: u32,
        ty: Option<u32>,
        body: impl FnOnce(&mut Self, u32) -> Option<u32>,
    ) -> R<Option<u32>> {
        let Some((ok, word)) = self.mem_word_in_view(place, k) else {
            let p = self.mem_word_ptr(place, k);
            return Ok(body(self, p));
        };
        let zero = ty.map(|_| self.uc(0));
        self.mem_checked(ok, ty, zero, |c| {
            let p = c.mem_word_ptr(word, 0);
            Ok(body(c, p))
        })
    }

    fn mem_ssbo_load_u32(&mut self, slot: u32, dword: u32) -> u32 {
        let (ptr, w) = self.mem_ssbo_load(false, 1, slot, dword);
        self.mem.words.push((ptr, w, true));
        w
    }

    fn mem_psb_load_u32(&mut self, addr: u32) -> u32 {
        let u = self.s.u32();
        let p = self.mem_psb_ptr(u, addr);
        let id = self.o(op::LOAD, u, &[p, MEMORY_ALIGNED, 4]);
        self.mem.words.push((p, id, true));
        id
    }

    fn mem_ssbo_load_f32(&mut self, slot: u32, dword: u32) -> u32 {
        let (ptr, w) = self.mem_ssbo_load(true, 1, slot, dword);
        self.mem.words.push((ptr, w, true));
        w
    }

    fn mem_psb_load_f32(&mut self, addr: u32) -> u32 {
        let f = self.s.f32();
        let p = self.mem_psb_ptr(f, addr);
        let id = self.o(op::LOAD, f, &[p, MEMORY_ALIGNED, 4]);
        self.mem.words.push((p, id, true));
        id
    }

    pub(super) fn mem_load_f32(&mut self, place: Place, k: u32) -> R<u32> {
        let f = self.s.f32();
        if let Place::Ssbo { slot, dword, len, redirect: Some(r) } = place
            && (k > 0 || r.in_view.is_some())
        {
            let d = self.mem_addc(dword, k);
            let ok = self.mem_ssbo_word_ok(d, len, r.in_view);
            let at = if k == 0 { r.first } else { self.mem_sel_u32(ok, d, r.first) };
            let w = self.mem_ssbo_load_f32(slot, at);
            let zero = self.s.fc(0.0);
            return Ok(self.sel(f, ok, w, zero));
        }
        match place {
            Place::Rba2 { slot, base, .. } => {
                let d = self.mem_addc(base, k);
                Ok(self.mem_ssbo_load_f32(slot, d))
            }
            Place::Psb(addr) => {
                let a = if k == 0 {
                    addr
                } else {
                    let c = self.mem_u64c(u64::from(4 * k));
                    self.mem_add64(addr, c)
                };
                Ok(self.mem_psb_load_f32(a))
            }
            Place::Ssbo { slot, dword, .. } if k == 0 => Ok(self.mem_ssbo_load_f32(slot, dword)),
            Place::Ssbo { .. } => {
                let Some((ok, Place::Ssbo { slot, dword: d, .. })) = self.mem_word_in_view(place, k) else {
                    unreachable!()
                };
                let zero = self.s.fc(0.0);
                let id = self.mem_checked(ok, Some(f), Some(zero), |c| Ok(Some(c.mem_ssbo_load_f32(slot, d))))?;
                id.ok_or_else(|| no("bounded float load without its value"))
            }
            Place::Lds { .. } | Place::Private { .. } => Err(no("typed f32 load outside SSBO or PSB")),
        }
    }

    pub(super) fn mem_load_word(&mut self, place: Place, k: u32) -> R<u32> {
        let u = self.s.u32();
        if let Place::Ssbo { slot, dword, len, redirect: Some(r) } = place
            && (k > 0 || r.in_view.is_some())
        {
            let d = self.mem_addc(dword, k);
            let ok = self.mem_ssbo_word_ok(d, len, r.in_view);
            let at = if k == 0 { r.first } else { self.mem_sel_u32(ok, d, r.first) };
            let w = self.mem_ssbo_load_u32(slot, at);
            let zero = self.uc(0);
            return Ok(self.sel(u, ok, w, zero));
        }
        match place {
            Place::Rba2 { slot, base, .. } => {
                let d = self.mem_addc(base, k);
                return Ok(self.mem_ssbo_load_u32(slot, d));
            }
            Place::Psb(addr) => {
                let a = if k == 0 {
                    addr
                } else {
                    let c = self.mem_u64c(u64::from(4 * k));
                    self.mem_add64(addr, c)
                };
                return Ok(self.mem_psb_load_u32(a));
            }
            Place::Ssbo { slot, dword, .. } if k == 0 => {
                return Ok(self.mem_ssbo_load_u32(slot, dword));
            }
            Place::Ssbo { .. } => {
                let Some((ok, Place::Ssbo { slot, dword: d, .. })) = self.mem_word_in_view(place, k) else {
                    unreachable!()
                };
                let zero = self.uc(0);
                let id = self.mem_checked(ok, Some(u), Some(zero), |c| Ok(Some(c.mem_ssbo_load_u32(slot, d))))?;
                return id.ok_or_else(|| no("bounded word load without its value"));
            }
            Place::Lds { .. } | Place::Private { .. } => {}
        }
        let id = self.mem_word_bounded(place, k, Some(u), |c, p| {
            let id = c.o(op::LOAD, u, &[p]);
            c.mem.words.push((p, id, true));
            Some(id)
        })?;
        id.ok_or_else(|| no("bounded word load without its value"))
    }

    pub(super) fn mem_store_word(&mut self, place: Place, k: u32, w: u32) -> R<()> {
        self.mem_word_bounded(place, k, None, |c, p| {
            match place {
                Place::Psb(_) => c.f.raw(op::STORE, &[p, w, MEMORY_ALIGNED, 4]),
                _ => c.f.raw(op::STORE, &[p, w]),
            }
            c.mem.words.push((p, w, false));
            None
        })
        .map(|_| ())
    }

    pub(super) fn mem_atomic_op(&mut self, opcode: u16, ty: u32, args: &[u32]) -> u32 {
        let r = self.o(opcode, ty, args);
        self.mem.atomic.get_or_insert((opcode, args[0], r));
        r
    }

    pub(super) fn mem_image_op(&mut self, opcode: u16, ty: u32, args: &[u32]) -> u32 {
        let r = self.o(opcode, ty, args);
        let coord = if matches!(opcode, op::IMAGE_QUERY_SIZE | op::IMAGE_QUERY_LEVELS) { 0 } else { args[1] };
        self.mem.image.get_or_insert((opcode, args[0], coord, r));
        r
    }

    pub(super) fn mem_image_write(&mut self, args: &[u32]) {
        self.f.raw(op::IMAGE_WRITE, args);
        self.mem.image.get_or_insert((op::IMAGE_WRITE, args[0], args[1], args[2]));
    }

    pub(super) fn mem_scope_of(place: Place) -> u32 {
        match place {
            Place::Lds { .. } | Place::Private { .. } => SCOPE_WORKGROUP,
            _ => SCOPE_DEVICE,
        }
    }

    pub(super) fn mem_store_subword(&mut self, place: Place, k: u32, shift: u32, mask: u32, w: u32) -> R<()> {
        let mask = self.uc(mask);
        let lo = self.uop(op::BITWISE_AND, w, mask);
        let placed = self.uop(op::SHIFT_LEFT_LOGICAL, lo, shift);
        let field = self.uop(op::SHIFT_LEFT_LOGICAL, mask, shift);
        let u = self.s.u32();
        let keep = self.o(op::NOT, u, &[field]);
        if let Place::Private { .. } = place {
            let old = self.mem_load_word(place, k)?;
            let kept = self.uop(op::BITWISE_AND, old, keep);
            let new = self.uop(op::BITWISE_OR, kept, placed);
            return self.mem_store_word(place, k, new);
        }
        let p = self.mem_word_ptr(place, k);
        let scope = self.uc(Self::mem_scope_of(place));
        let relaxed = self.uc(0);
        self.o(op::ATOMIC_AND, u, &[p, scope, relaxed, keep]);
        self.o(op::ATOMIC_OR, u, &[p, scope, relaxed, placed]);
        self.mem.subword.get_or_insert((p, keep, placed));
        Ok(())
    }

    pub(in crate::v2::emit_spirv) fn mem_to_words(&mut self, x: u32, ty: Ty) -> R<Vec<u32>> {
        let u = self.s.u32();
        Ok(match ty {
            Ty::S(Scalar::U64 | Scalar::F64) => {
                let u2 = self.s.uvec(2);
                let v = self.bitcast(u2, x);
                let lo = self
                    .composite_elem(v, u, 0)
                    .unwrap_or_else(|| self.o(op::COMPOSITE_EXTRACT, u, &[v, 0]));
                let hi = self
                    .composite_elem(v, u, 1)
                    .unwrap_or_else(|| self.o(op::COMPOSITE_EXTRACT, u, &[v, 1]));
                vec![lo, hi]
            }
            Ty::S(_) => vec![self.bits32(x, ty)?],
            Ty::V(Scalar::F16, 2) if self.native_half => vec![self.bitcast(u, x)],
            Ty::V(s, n) => {
                let et = self.scalar(s);
                let mut parts = Vec::new();
                for i in 0..u32::from(n) {
                    let e = match self.composite_elem(x, et, i as usize) {
                        Some(e) => e,
                        None => self.o(op::COMPOSITE_EXTRACT, et, &[x, i]),
                    };
                    parts.extend(self.mem_to_words(e, Ty::S(s))?);
                }
                if s.bits() != 16 {
                    return Ok(parts);
                }
                let sh = self.uc(16);
                parts
                    .chunks(2)
                    .map(|p| match p {
                        [lo, hi] => {
                            let h = self.uop(op::SHIFT_LEFT_LOGICAL, *hi, sh);
                            self.uop(op::BITWISE_OR, *lo, h)
                        }
                        [lo] => *lo,
                        _ => unreachable!(),
                    })
                    .collect()
            }
            _ => return Err(no("value has no memory layout")),
        })
    }

    pub(super) fn mem_from_words(&mut self, w: &[u32], ty: Ty) -> R<u32> {
        let need = ty.bits().ok_or_else(|| no("value has no memory layout"))?.div_ceil(32) as usize;
        if w.len() < need {
            return Err(no("access narrower than its result"));
        }
        Ok(match ty {
            Ty::S(Scalar::U64 | Scalar::F64) => {
                let u2 = self.s.uvec(2);
                let v = self.composite_construct(u2, vec![w[0], w[1]]);
                let t = self.repr(ty)?;
                self.bitcast(t, v)
            }
            Ty::S(_) => self.from_bits32(w[0], ty)?,
            Ty::V(Scalar::F16, 2) if self.native_half => {
                let t = self.repr(ty)?;
                self.bitcast(t, w[0])
            }
            Ty::V(s, n) => {
                let t = self.repr(ty)?;
                let sh = self.uc(16);
                let mut parts = Vec::new();
                for i in 0..usize::from(n) {
                    parts.push(match s.bits() {
                        16 => {
                            let word = w[i / 2];
                            let p = if i % 2 == 1 {
                                self.uop(op::SHIFT_RIGHT_LOGICAL, word, sh)
                            } else {
                                word
                            };
                            self.from_bits32(p, Ty::S(s))?
                        }
                        32 => self.from_bits32(w[i], Ty::S(s))?,
                        64 => self.mem_from_words(&w[2 * i..2 * i + 2], Ty::S(s))?,
                        _ => return Err(no("vector element width")),
                    });
                }
                self.composite_construct_opt(t, parts, self.mem.active_extract_only && !self.mem.in_phi_merge)
            }
            _ => return Err(no("value has no memory layout")),
        })
    }
}
