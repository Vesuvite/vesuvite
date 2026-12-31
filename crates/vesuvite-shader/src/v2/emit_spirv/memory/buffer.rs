use super::*;

impl Ctx<'_> {
    pub(super) fn mem_byte_offset(
        &mut self,
        offset: Option<ValueId>,
        soffset: Option<ValueId>,
        constant: i32,
        no_wrap: bool,
    ) -> (u32, Option<u32>) {
        let mut acc: Option<u32> = None;
        let mut fits: Option<u32> = None;
        let mut and = |c: &mut Self, ok: u32| fits = Some(fits.map_or(ok, |f| c.mem_band(f, ok)));
        for o in [offset, soffset].into_iter().flatten() {
            let x = self.val(o);
            acc = Some(match acc {
                None => x,
                Some(a) => {
                    let sum = self.mem_add(a, x);
                    if !no_wrap {
                        let ok = self.mem_icmp(op::U_GREATER_THAN_EQUAL, sum, x);
                        and(self, ok);
                    }
                    sum
                }
            });
        }
        let k = self.uc(constant as u32);
        let byte = match acc {
            None => k,
            Some(a) if constant == 0 => a,
            Some(a) => {
                let sum = self.mem_add(a, k);
                if !no_wrap {
                    let ok = if constant > 0 {
                        self.mem_icmp(op::U_GREATER_THAN_EQUAL, sum, a)
                    } else {
                        self.mem_icmp(op::U_LESS_THAN_EQUAL, sum, a)
                    };
                    and(self, ok);
                }
                sum
            }
        };
        (byte, fits)
    }

    pub(super) fn mem_extent(m: &MemAccess, data_ty: Option<Ty>) -> (u32, Option<u32>) {
        access_extent(m, data_ty)
    }

    pub(super) fn mem_data_ty(&self, m: &MemAccess) -> Option<Ty> {
        m.data.as_slice().first().map(|&d| self.value(d).ty)
    }

    pub(super) fn mem_store_data(&mut self, m: &MemAccess) -> R<Vec<u32>> {
        let &[d] = m.data.as_slice() else {
            return Err(no("store without one data value"));
        };
        let t = self.value(d).ty;
        let x = self.val(d);
        self.mem_to_words(x, t)
    }

    pub(super) fn mem_on_place(
        &mut self,
        m: &MemAccess,
        place: impl Fn(&mut Self, u32) -> Place,
        byte: u32,
    ) -> R<Option<u32>> {
        let dword = self.mem_shr_u32(byte, 2);
        self.mem_on_dword(m, place, dword, byte)
    }

    fn can_typed_f32_load(&self, m: &MemAccess, sub: Option<u32>) -> bool {
        // Paired LanePairs effects require u32 words for EmissionTrace::check_words; Exact preserves raw sNaN bits.
        self.relaxed()
            && !self.mem.active_paired
            && m.op == MemOp::Load
            && sub.is_none()
            && matches!(m.result, Some(Ty::F32 | Ty::V(Scalar::F32, _)))
    }

    fn mem_on_dword(
        &mut self,
        m: &MemAccess,
        place: impl Fn(&mut Self, u32) -> Place,
        dword: u32,
        byte: u32,
    ) -> R<Option<u32>> {
        let wide = self.mem.active_wide.take();
        let data_ty = self.mem_data_ty(m);
        let (bytes, sub) = Self::mem_extent(m, data_ty);
        let pl = place(self, dword);
        if matches!(pl, Place::Rba2 { .. }) && m.op != MemOp::Load {
            return Err(no("unguarded robust-access place for a store or atomic"));
        }
        let shift = sub.map(|_| {
            let (lane, three) = (self.uc(4 - bytes), self.uc(3));
            let at = self.uop(op::BITWISE_AND, byte, lane);
            self.uop(op::SHIFT_LEFT_LOGICAL, at, three)
        });
        match m.op {
            MemOp::Load => {
                let ty = m.result.ok_or_else(|| no("load without a result"))?;
                let n = bytes.div_ceil(4);
                let live = self.mem.active_load_mask.filter(|_| sub.is_none() && n > 1);
                let can_wide = matches!(pl, Place::Rba2 { .. } | Place::Psb(_));
                let typed_f32 = self.can_typed_f32_load(m, sub)
                    && matches!(pl, Place::Rba2 { .. } | Place::Psb(_) | Place::Ssbo { .. });
                if can_wide && let Some(width) = wide.filter(|&w| live.is_none() && sub.is_none() && n % w == 0) {
                    return self.mem_wide_load(pl, n, width, ty, typed_f32).map(Some);
                }
                if typed_f32 {
                    let mut w = Vec::with_capacity(n as usize);
                    let mut window2: Option<Place> = None;
                    for k in 0..n {
                        if live.is_some_and(|mask| mask & (1u32 << k) == 0) {
                            w.push(self.s.fc(0.0));
                        } else if let Place::Rba2 { .. } = pl {
                            let window = match window2 {
                                _ if k < D3_WINDOW_WORDS => pl,
                                Some(second) => second,
                                None => *window2.insert(self.mem_rba2_window2(pl)),
                            };
                            w.push(self.mem_load_f32(window, k % D3_WINDOW_WORDS)?);
                        } else {
                            w.push(self.mem_load_f32(pl, k)?);
                        }
                    }
                    if ty == Ty::F32 {
                        return Ok(Some(w[0]));
                    }
                    let t = self.repr(ty)?;
                    return Ok(Some(self.composite_construct_opt(
                        t,
                        w,
                        self.mem.active_extract_only && !self.mem.in_phi_merge,
                    )));
                }
                let mut w = Vec::new();
                let mut window2: Option<Place> = None;
                for k in 0..n {
                    if live.is_some_and(|mask| mask & (1u32 << k) == 0) {
                        w.push(self.uc(0));
                    } else if let Place::Rba2 { .. } = pl {
                        let window = match window2 {
                            _ if k < D3_WINDOW_WORDS => pl,
                            Some(second) => second,
                            None => *window2.insert(self.mem_rba2_window2(pl)),
                        };
                        w.push(self.mem_load_word(window, k % D3_WINDOW_WORDS)?);
                    } else {
                        w.push(self.mem_load_word(pl, k)?);
                    }
                }
                if let (Some(sh), Some(mask)) = (shift, sub) {
                    w[0] = self.uop(op::SHIFT_RIGHT_LOGICAL, w[0], sh);
                    if ty.bits() > Some(8 * bytes) {
                        let mask = self.uc(mask);
                        w[0] = self.uop(op::BITWISE_AND, w[0], mask);
                    }
                }
                Ok(Some(self.mem_from_words(&w, ty)?))
            }
            MemOp::Store => {
                let words = self.mem_store_data(m)?;
                if let (Some(sh), Some(mask)) = (shift, sub) {
                    self.mem_store_subword(pl, 0, sh, mask, words[0])?;
                    return Ok(None);
                }
                for (k, w) in words.into_iter().enumerate() {
                    self.mem_store_word(pl, k as u32, w)?;
                }
                Ok(None)
            }
            MemOp::Atomic { op: aop, .. } => {
                if sub.is_some() || bytes != 4 {
                    return Err(no("sub-dword or 64-bit atomic on a dword array"));
                }
                let p = self.mem_word_ptr(pl, 0);
                let scope = Self::mem_scope_of(pl);
                let r = self.emit_atomic(p, scope, aop, m, false)?;
                match m.result {
                    Some(ty) => Ok(Some(self.from_bits32(r, ty)?)),
                    None => Ok(Some(r)),
                }
            }
            _ => Err(no("memory operation on a dword array")),
        }
    }

    fn mem_clamp_sentinel(&mut self, dw: u32) -> u32 {
        let (u, sent) = (self.s.u32(), self.uc(D3_OOB_SENTINEL_DWORD));
        self.g(glsl::U_MIN, u, &[dw, sent])
    }

    fn mem_rba2_window2(&mut self, pl: Place) -> Place {
        let Place::Rba2 { slot, base, clamp_window2 } = pl else { return pl };
        let next = self.mem_addc(base, D3_WINDOW_WORDS);
        let base = if clamp_window2 { self.mem_clamp_sentinel(next) } else { next };
        Place::Rba2 { slot, base, clamp_window2 }
    }

    fn mem_wide_load(&mut self, pl: Place, n: u32, width: u32, ty: Ty, typed_f32: bool) -> R<u32> {
        let elem = if typed_f32 { self.s.f32() } else { self.s.u32() };
        let vt = self.s.vec(elem, width);
        let mut vecs = Vec::new();
        let mut window2: Option<Place> = None;
        for k in (0..n).step_by(width as usize) {
            vecs.push(match pl {
                Place::Rba2 { .. } => {
                    let window = match window2 {
                        _ if k < D3_WINDOW_WORDS => pl,
                        Some(second) => second,
                        None => *window2.insert(self.mem_rba2_window2(pl)),
                    };
                    let Place::Rba2 { slot, base, .. } = window else { unreachable!() };
                    let at = self.mem_shr_u32(base, width.trailing_zeros());
                    let k_in_win = k % D3_WINDOW_WORDS;
                    let at = self.mem_addc(at, k_in_win / width);
                    self.mem_ssbo_load(typed_f32, width, slot, at).1
                }
                Place::Psb(addr) => {
                    let a = if k == 0 {
                        addr
                    } else {
                        let c = self.mem_u64c(u64::from(4 * k));
                        self.mem_add64(addr, c)
                    };
                    self.mem_psb_load(vt, a, 4)
                }
                _ => return Err(no("wide load outside a robust set-0 view or a physical address")),
            });
        }
        if let [v] = vecs[..] {
            if typed_f32 && ty == Ty::V(Scalar::F32, width as u8) {
                return Ok(v);
            }
            if !typed_f32 && ty == Ty::V(Scalar::U32, width as u8) {
                return Ok(v);
            }
            if !typed_f32 && ty == Ty::V(Scalar::F32, width as u8) {
                let t = self.repr(ty)?;
                return Ok(self.bitcast(t, v));
            }
        }
        let mut w = Vec::new();
        for v in vecs {
            for i in 0..width {
                w.push(self.o(op::COMPOSITE_EXTRACT, elem, &[v, i]));
            }
        }
        if typed_f32 {
            let t = self.repr(ty)?;
            return Ok(self.composite_construct_opt(
                t,
                w,
                self.mem.active_extract_only && !self.mem.in_phi_merge,
            ));
        }
        self.mem_from_words(&w, ty)
    }

    pub(super) fn emit_buffer(&mut self, m: &MemAccess) -> R<Option<u32>> {
        let d3_pred = self.mem.active_d3_pred.take();
        if let Address::BufferSlot { slot, byte } = m.address {
            let slot_id = self.val(slot);
            if self.desc_flags(slot).contains(DescFlags::UNIFORM_SLOT) {
                self.mem.uniform_slots.insert(slot_id);
            }
            let byte_id = self.val(byte);
            let data_ty = self.mem_data_ty(m);
            let (bytes, sub) = Self::mem_extent(m, data_ty);
            let n = bytes.div_ceil(4);
            if self.mem.active_rba2 {
                if n > D3_MAX_LOAD_WORDS {
                    return Err(no("robust set-0 load wider than the sentinel's headroom"));
                }
                if let Some(rows) = self.mem.active_rows.take() {
                    return self.mem_row_load(m, slot_id, &rows, byte_id, d3_pred).map(Some);
                }
                let dw = self.mem_shr_u32(byte_id, 2);
                let base = match d3_pred {
                    Some(p) => {
                        let sent = self.uc(D3_OOB_SENTINEL_DWORD);
                        self.mem_sel_u32(p, dw, sent)
                    }
                    None => dw,
                };
                return self.mem_on_dword(
                    m,
                    |_, _| Place::Rba2 { slot: slot_id, base, clamp_window2: n > D3_WINDOW_WORDS },
                    base,
                    byte_id,
                );
            }
            if d3_pred.is_some() {
                return Err(no("branchless D3 predicate outside robust set-0 loads"));
            }
            if n == 1 || matches!(m.op, MemOp::Atomic { .. }) {
                return self.mem_on_place(
                    m,
                    |_, dword| Place::Ssbo { slot: slot_id, dword, len: 0, redirect: None },
                    byte_id,
                );
            }
            let (var, block) = if m.op == MemOp::Load {
                self.mem_ssbo_for_load(self.can_typed_f32_load(m, sub), 1)
            } else {
                self.mem_ssbo()
            };
            let len = self.mem_ssbo_len(var, block, slot_id);
            return self.mem_on_place(
                m,
                |_, dword| Place::Ssbo {
                    slot: slot_id,
                    dword,
                    len,
                    redirect: (m.op == MemOp::Load).then_some(Redirect { first: dword, in_view: None }),
                },
                byte_id,
            );
        }
        let d = m.descriptor.ok_or_else(|| no("buffer access without a descriptor"))?;
        let Address::Offset { index, offset, soffset, constant } = m.address else {
            return Err(no("buffer access without a buffer offset"));
        };
        if m.format.is_some() || self.value(d).ty == Ty::Desc(DescKind::TypedBuffer) {
            if d3_pred.is_some() {
                return Err(no("branchless D3 predicate on a typed view"));
            }
            return self.emit_typed_buffer(m, d, index, offset, soffset, constant);
        }
        match self.desc_repr(d) {
            Some(DescRepr::Bda) if index.is_some() => {
                Err(no("indexed access through a root buffer address"))
            }
            Some(DescRepr::Bda) => Err(no("unlowered BDA buffer access in emit_spirv")),
            Some(DescRepr::Slot) => Err(no("unlowered raw buffer slot access in emit_spirv")),
            None => Err(no("descriptor representation")),
        }
    }

    /// A constant-buffer load through the `vec4`s that hold its live dwords; the others read as zero.
    fn mem_row_load(&mut self, m: &MemAccess, slot: u32, rows: &[u32], byte: u32, kept: Option<u32>) -> R<u32> {
        self.mem_parts_load(m, 4, rows, byte, |c, float, row| {
            let mut at = c.uc(row);
            if let Some(p) = kept {
                let past = c.uc(D3_OOB_SENTINEL_DWORD >> 2);
                at = c.mem_sel_u32(p, at, past);
            }
            c.mem_ssbo_load(float, 4, slot, at).1
        })
    }

    /// Constants of the view at card address `view`: the `vec4`s that hold the live dwords, or those dwords alone. The host has
    /// checked how long the view is.
    fn mem_constant_load(&mut self, m: &MemAccess, view: u32) -> R<u32> {
        let first = addressed_byte(m).ok_or_else(|| no("constants by address at no fixed offset"))?;
        if m.op != MemOp::Load || self.mem.active_paired {
            return Err(no("constants by address other than one load for all lanes"));
        }
        let (width, parts) = match self.mem.active_rows.take() {
            Some(rows) => (4, rows),
            None => (1, live_dwords(m, self.mem.active_load_mask.unwrap_or(0), first).collect()),
        };
        let byte = self.uc(first);
        self.mem_parts_load(m, width, &parts, byte, |c, float, part| {
            let elem = if float { c.s.f32() } else { c.s.u32() };
            let ty = if width == 1 { elem } else { c.s.vec(elem, width) };
            let at = c.address_past(view, 4 * width * part);
            c.mem_readonly_load(ty, at, 4 * width)
        })
    }

    /// The load `m` from fixed byte `byte` on, made of `parts`, each `width` dwords that lie at a multiple of it; dwords in none read as zero.
    fn mem_parts_load(&mut self, m: &MemAccess, width: u32, parts: &[u32], byte: u32, load: impl Fn(&mut Self, bool, u32) -> u32) -> R<u32> {
        let ty = m.result.ok_or_else(|| no("load without a result"))?;
        let first = self.literal(byte).ok_or_else(|| no("constant rows without a constant offset"))? >> 2;
        let (bytes, sub) = access_extent(m, None);
        let float = self.can_typed_f32_load(m, sub);
        let (elem, zero) = if float { (self.s.f32(), self.s.fc(0.0)) } else { (self.s.u32(), self.uc(0)) };
        let mut loaded = Vec::new();
        for &part in parts {
            loaded.push((part, load(self, float, part)));
        }
        let mut words = Vec::new();
        for d in first..first + bytes.div_ceil(4) {
            words.push(match loaded.iter().find(|l| l.0 == d / width) {
                Some(&(_, v)) if width == 1 => v,
                Some(&(_, v)) => self.o(op::COMPOSITE_EXTRACT, elem, &[v, d % width]),
                None => zero,
            });
        }
        if let Some(mask) = sub {
            let (lane, three) = (self.uc(4 - bytes), self.uc(3));
            let at = self.uop(op::BITWISE_AND, byte, lane);
            let sh = self.uop(op::SHIFT_LEFT_LOGICAL, at, three);
            words[0] = self.uop(op::SHIFT_RIGHT_LOGICAL, words[0], sh);
            if ty.bits() > Some(8 * bytes) {
                let mask = self.uc(mask);
                words[0] = self.uop(op::BITWISE_AND, words[0], mask);
            }
        }
        if !float {
            return self.mem_from_words(&words, ty);
        }
        if ty == Ty::F32 {
            return Ok(words[0]);
        }
        let t = self.repr(ty)?;
        Ok(self.composite_construct_opt(t, words, self.mem.active_extract_only && !self.mem.in_phi_merge))
    }

    pub(super) fn mem_result_carrier(&mut self, m: &MemAccess) -> R<Option<u32>> {
        m.result.map(|t| self.repr(t)).transpose()
    }

    pub(super) fn emit_pointer(&mut self, m: &MemAccess) -> R<Option<u32>> {
        let Address::Pointer { address, offset, constant } = m.address else {
            return Err(no("pointer access without an address"));
        };
        let base = self.val(address);
        if self.mem.active_by_address {
            return self.mem_constant_load(m, base).map(Some);
        }
        let (a, total_const) = match offset {
            Some(o) => {
                let x = self.val(o);
                if let Some(c) = self.literal(x) {
                    (base, u64::from(c).wrapping_add(i64::from(constant) as u64))
                } else {
                    let off = self.mem_zext64(x);
                    (self.mem_add64(base, off), i64::from(constant) as u64)
                }
            }
            None => (base, i64::from(constant) as u64),
        };
        let addr = if total_const == 0 {
            a
        } else {
            let k = self.mem_u64c(total_const);
            self.mem_add64(a, k)
        };
        let data_ty = self.mem_data_ty(m);
        if matches!(m.op, MemOp::Atomic { .. }) && data_ty.and_then(Ty::bits) == Some(64) {
            return self.emit_atomic64(m, addr);
        }
        let (_, sub) = Self::mem_extent(m, data_ty);
        let low = if sub.is_some() {
            let u = self.s.u32();
            self.o(op::U_CONVERT, u, &[addr])
        } else {
            0
        };
        let t = self.mem_u64t();
        let not3 = self.mem_u64c(!3);
        let dword_addr = self.o(op::BITWISE_AND, t, &[addr, not3]);
        self.mem_on_dword(m, |_, _| Place::Psb(dword_addr), 0, low)
    }
}
