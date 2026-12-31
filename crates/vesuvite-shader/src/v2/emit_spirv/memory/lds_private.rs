use super::*;

impl Ctx<'_> {
    /// `image_bvh*_intersect_ray` over title memory: the node test as one interned helper on the physical base.
    pub(super) fn emit_bvh(&mut self, m: &MemAccess) -> R<u32> {
        let Address::Ray(parts) = &m.address else {
            return Err(no("ray test without a ray address"));
        };
        if m.space != MemSpace::Global || m.descriptor.is_some() {
            return Err(no("BVH descriptor carrier"));
        }
        let (f, u64t) = (self.s.f32(), self.mem_u64t());
        let mut all = Vec::new();
        for &p in parts {
            let ty = self.value(p).ty;
            let x = self.val(p);
            all.push(self.bits32(x, ty)?);
        }
        let [d0, d1, ref w @ ..] = all[..] else {
            return Err(no("ray test without its descriptor dwords"));
        };
        let u2 = self.s.uvec(2);
        let (byte, sort_bit) = (self.uc(0xff), self.uc(crate::bvh::BOX_SORT));
        let hi = self.uop(op::BITWISE_AND, d1, byte);
        let v = self.o(op::COMPOSITE_CONSTRUCT, u2, &[d0, hi]);
        let units = self.bitcast(u64t, v);
        let eight = self.mem_u64c(8);
        let base = self.o(op::SHIFT_LEFT_LOGICAL, u64t, &[units, eight]);
        let sort = self.uop(op::BITWISE_AND, d1, sort_bit);
        let ray = 4 + if m.flags.a16 { 3 } else { 6 };
        let wide = match w.len().checked_sub(ray) {
            Some(1) => false,
            Some(2) => true,
            _ => return Err(no("ray address of the wrong length")),
        };
        let (ptr, rest) = if wide {
            let v = self.o(op::COMPOSITE_CONSTRUCT, u2, &[w[0], w[1]]);
            (self.bitcast(u64t, v), &w[2..])
        } else {
            (self.mem_zext64(w[0]), &w[1..])
        };
        let mut fl = Vec::new();
        if m.flags.a16 {
            for &x in &rest[..4] {
                fl.push(self.bitcast(f, x));
            }
            let (mask, sh) = (self.uc(0xffff), self.uc(16));
            for &x in &rest[4..] {
                let l = self.uop(op::BITWISE_AND, x, mask);
                let h = self.uop(op::SHIFT_RIGHT_LOGICAL, x, sh);
                fl.push(self.call(HelperKey::H2F, &[l])?);
                fl.push(self.call(HelperKey::H2F, &[h])?);
            }
        } else {
            for &x in rest {
                fl.push(self.bitcast(f, x));
            }
        }
        let v3 = self.s.vec(f, 3);
        let vec3 = |c: &mut Self, at: usize| c.o(op::COMPOSITE_CONSTRUCT, v3, &fl[at..at + 3]);
        let (origin, dir, inv) = (vec3(self, 1), vec3(self, 4), vec3(self, 7));
        let r = self.call(HelperKey::Bvh, &[base, sort, ptr, fl[0], origin, dir, inv])?;
        let (function, _) = self.helper(HelperKey::Bvh)?;
        self.mem.ray.get_or_insert((function, r));
        Ok(r)
    }
    /// LDS: dword array sized by the module, bounds checked before every access.
    pub(super) fn emit_lds(&mut self, m: &MemAccess) -> R<Option<u32>> {
        let Address::Lds { address, .. } = m.address else {
            return Err(no("LDS access without an LDS address"));
        };
        let base = self.val(address);
        self.emit_lds_at(m, base)
    }

    /// Declare the guest LDS `Workgroup` array once, zero-initialized via `OpConstantNull` when the host supports `shaderZeroInitializeWorkgroupMemory`.
    fn ensure_lds(&mut self) -> R<u32> {
        if let Some(var) = self.mem.lds {
            return Ok(var);
        }
        let words = self.m.lds_bytes / 4;
        if words == 0 {
            return Err(no("LDS access without an LDS allocation"));
        }
        let u = self.s.u32();
        let n = self.uc(words);
        let arr = self.s.ty(TypeKey::Array(u, n, None));
        let var = if self.zero_init_workgroup_memory {
            self.s.global_null(storage::WORKGROUP, arr)
        } else {
            self.s.global(storage::WORKGROUP, arr)
        };
        self.mem.lds = Some(var);
        Ok(var)
    }

    /// Cooperative guest LDS zero-init fallback when the host lacks `shaderZeroInitializeWorkgroupMemory`.
    pub(in crate::v2::emit_spirv) fn lds_zero_init_prologue(&mut self) -> R<()> {
        if !super::super::super::schedule::needs_lds_zero_init(self.plan) {
            return Ok(());
        }
        let Some([wx, wy, wz]) = self.plan.execution().physical else {
            return Ok(());
        };
        let wg_size = wx.saturating_mul(wy).saturating_mul(wz);
        if wg_size == 0 {
            return Ok(());
        }
        let words = self.m.lds_bytes / 4;
        let var = self.ensure_lds()?;
        let tid = if self.subgroup_logical() {
            let sg_id = self.builtin_u32(builtin::SUBGROUP_ID);
            let lane = self.builtin_u32(builtin::SUBGROUP_LOCAL_INVOCATION_ID);
            let shift = self.uc(self.plan.execution().effective.lanes().trailing_zeros());
            let base = self.uop(op::SHIFT_LEFT_LOGICAL, sg_id, shift);
            self.uop(op::BITWISE_OR, base, lane)
        } else {
            self.builtin_u32(builtin::LOCAL_INVOCATION_INDEX)
        };
        let u = self.s.u32();
        let ptr_u = self.s.ptr(storage::WORKGROUP, u);
        let (zero, limit) = (self.uc(0), self.uc(words));
        let header = self.f.label;
        let merge = self.s.id();
        if words <= wg_size {
            let ok = self.icmp(op::U_LESS_THAN, tid, limit);
            let body = self.s.id();
            self.f.raw(op::SELECTION_MERGE, &[merge, 0]);
            self.f.raw(op::BRANCH_CONDITIONAL, &[ok, body, merge]);
            self.f.label(body);
            let p = self.o(op::ACCESS_CHAIN, ptr_u, &[var, tid]);
            self.f.raw(op::STORE, &[p, zero]);
            self.f.raw(op::BRANCH, &[merge]);
            self.f.label(merge);
        } else {
            let step = self.uc(wg_size);
            let (loop_hdr, body, cont) = (self.s.id(), self.s.id(), self.s.id());
            self.f.raw(op::BRANCH, &[loop_hdr]);
            self.f.label(loop_hdr);
            let next = self.s.id();
            let idx = self.o(op::PHI, u, &[tid, header, next, cont]);
            let ok = self.icmp(op::U_LESS_THAN, idx, limit);
            self.f.raw(op::LOOP_MERGE, &[merge, cont, 0]);
            self.f.raw(op::BRANCH_CONDITIONAL, &[ok, body, merge]);
            self.f.label(body);
            let p = self.o(op::ACCESS_CHAIN, ptr_u, &[var, idx]);
            self.f.raw(op::STORE, &[p, zero]);
            self.f.raw(op::BRANCH, &[cont]);
            self.f.label(cont);
            self.f.raw(op::I_ADD, &[u, next, idx, step]);
            self.f.raw(op::BRANCH, &[loop_hdr]);
            self.f.label(merge);
        }
        let (scope, sem) = (self.uc(SCOPE_WORKGROUP), self.uc(super::super::types::BARRIER_SEMANTICS));
        self.f.raw(op::CONTROL_BARRIER, &[scope, scope, sem]);
        self.layout.lds_zero_init = Some(super::super::super::schedule::LdsZeroInitLayout { var, merge });
        Ok(())
    }

    fn emit_lds_at(&mut self, m: &MemAccess, base: u32) -> R<Option<u32>> {
        let Address::Lds { offsets, .. } = m.address else {
            return Err(no("LDS access without an LDS address"));
        };
        let words = self.m.lds_bytes / 4;
        if words == 0 {
            return Err(no("LDS access without an LDS allocation"));
        }
        let var = self.ensure_lds()?;
        let data_ty = self.mem_data_ty(m);
        let pair = match m.op {
            MemOp::Load => matches!(m.result, Some(Ty::V(_, 2))),
            MemOp::Store => matches!(data_ty, Some(Ty::V(_, 2))),
            _ => false,
        };
        if !pair {
            let byte = self.mem_addc(base, u32::from(offsets[0]));
            let (bytes, _) = Self::mem_extent(m, data_ty);
            return self.lds_bounded(m, var, byte, bytes, words);
        }
        self.emit_lds_pair(m, var, base, offsets, words)
    }

    /// `(byte >> 2) < words - (dwords - 1)`: every dword of a `bytes`-wide access at `byte` lies in a `words` array.
    pub(super) fn words_in_bounds(&mut self, byte: u32, bytes: u32, words: u32) -> u32 {
        let two = self.uc(2);
        let dword = self.uop(op::SHIFT_RIGHT_LOGICAL, byte, two);
        let limit = self.uc(words - (bytes.div_ceil(4) - 1).min(words));
        self.icmp(op::U_LESS_THAN, dword, limit)
    }

    fn lds_bounded(
        &mut self,
        m: &MemAccess,
        var: u32,
        byte: u32,
        bytes: u32,
        words: u32,
    ) -> R<Option<u32>> {
        let ok = self.words_in_bounds(byte, bytes, words);
        let ty = self.mem_result_carrier(m)?;
        self.mem_checked(ok, ty, None, |c| c.mem_on_place(m, |_, dword| Place::Lds { var, dword }, byte))
    }

    /// `ds_read2`/`ds_write2`: two elements at two offsets, each checked on its own.
    fn emit_lds_pair(
        &mut self,
        m: &MemAccess,
        var: u32,
        base: u32,
        offsets: [u16; 2],
        words: u32,
    ) -> R<Option<u32>> {
        let u = self.s.u32();
        let zero = self.uc(0);
        let two = self.uc(2);
        let total = match m.op {
            MemOp::Load => m.result.and_then(Ty::bits).unwrap_or(64) / 32,
            _ => self.mem_data_ty(m).and_then(Ty::bits).unwrap_or(64) / 32,
        };
        let per = total / 2;
        let data = match m.op {
            MemOp::Store => self.mem_store_data(m)?,
            MemOp::Load => Vec::new(),
            _ => return Err(no("LDS pair operation")),
        };
        let mut out = Vec::new();
        for (i, off) in offsets.iter().enumerate() {
            let byte = self.mem_addc(base, u32::from(*off));
            let dword = self.uop(op::SHIFT_RIGHT_LOGICAL, byte, two);
            let limit = self.uc(words - (per - 1).min(words));
            let ok = self.icmp(op::U_LESS_THAN, dword, limit);
            for k in 0..per {
                let idx = i as u32 * per + k;
                match m.op {
                    MemOp::Load => {
                        let r = self.mem_checked(ok, Some(u), Some(zero), |c| {
                            Ok(Some(c.mem_load_word(Place::Lds { var, dword }, k)?))
                        })?;
                        out.push(r.unwrap_or(zero));
                    }
                    _ => {
                        let w = data[idx as usize];
                        self.mem_checked(ok, None, None, |c| {
                            c.mem_store_word(Place::Lds { var, dword }, k, w)?;
                            Ok(None)
                        })?;
                    }
                }
            }
        }
        match (m.op, m.result) {
            (MemOp::Load, Some(ty)) => Ok(Some(self.mem_from_words(&out, ty)?)),
            _ => Ok(None),
        }
    }

    /// Private scratch: one function-scope dword array sized by `private_words`.
    pub(super) fn emit_private(&mut self, m: &MemAccess) -> R<Option<u32>> {
        let words = self.m.private_words;
        if words == 0 {
            return Err(no("private access without a private allocation"));
        }
        let var = match self.mem.private {
            Some(v) => v,
            None => {
                let u = self.s.u32();
                let n = self.uc(words);
                let arr = self.s.ty(TypeKey::Array(u, n, None));
                let p = self.s.ptr(storage::FUNCTION, arr);
                let id = self.s.id();
                inst(&mut self.vars, op::VARIABLE, &[p, id, storage::FUNCTION]);
                self.mem.private = Some(id);
                id
            }
        };
        let byte = match m.address {
            Address::Offset {
                index: None,
                offset,
                soffset,
                constant,
            } => self.mem_byte_offset(offset, soffset, constant, true).0,
            Address::Pointer { .. } | Address::Offset { .. } => {
                return Err(no("private access with an unsupported address"));
            }
            _ => return Err(no("private access without an offset")),
        };
        let data_ty = self.mem_data_ty(m);
        let (bytes, _) = Self::mem_extent(m, data_ty);
        let ok = self.words_in_bounds(byte, bytes, words);
        let ty = self.mem_result_carrier(m)?;
        self.mem_checked(ok, ty, None, |c| {
            c.mem_on_place(m, |_, d| Place::Private { var, dword: d }, byte)
        })
    }

    /// The module's code constants as one initialized private `u32` array.
    fn mem_code_consts(&mut self) -> R<(u32, u32)> {
        if let Some(v) = self.mem.code {
            return Ok(v);
        }
        let words = match &self.m.code_consts {
            Some(c) if !c.words.is_empty() => c.words.clone(),
            _ => return Err(no("code constant load without a code constant table")),
        };
        let len = u32::try_from(words.len()).map_err(|_| no("code constant table length"))?;
        let u = self.s.u32();
        let n = self.uc(len);
        let arr = self.s.ty(TypeKey::Array(u, n, None));
        let parts: Vec<u32> = words.iter().map(|&w| self.uc(w)).collect();
        let init = self.s.composite(arr, &parts);
        let p = self.s.ptr(STORAGE_PRIVATE, arr);
        let var = self.s.id();
        inst(&mut self.s.globals, op::VARIABLE, &[p, var, STORAGE_PRIVATE, init]);
        self.s.variables.push(var);
        self.mem.code = Some((var, len));
        Ok((var, len))
    }

    /// A table-relative code constant load: each dword bounds-checked in u64, its index clamped, and 0 past the end.
    pub(super) fn emit_code_const(&mut self, m: &MemAccess) -> R<u32> {
        if m.op != MemOp::Load || m.descriptor.is_some() {
            return Err(no("code constant access other than a load"));
        }
        let ty = m.result.ok_or_else(|| no("load without a result"))?;
        let bits = ty.bits().ok_or_else(|| no("value has no memory layout"))?;
        if bits % 32 != 0 {
            return Err(no("sub-dword code constant load"));
        }
        let (parts, constant): (Vec<ValueId>, i32) = match m.address {
            Address::Offset { index: None, offset, soffset, constant } => (offset.into_iter().chain(soffset).collect(), constant),
            Address::Pointer { address, offset, constant } => (std::iter::once(address).chain(offset).collect(), constant),
            _ => return Err(no("code constant load without a table offset")),
        };
        let (var, len) = self.mem_code_consts()?;
        let mut rel = self.mem_u64c(i64::from(constant) as u64);
        for p in parts {
            let x = self.val(p);
            let wide = match self.value(p).ty {
                Ty::S(Scalar::U64) => x,
                Ty::S(Scalar::U32) => self.mem_zext64(x),
                _ => return Err(no("code constant offset type")),
            };
            rel = self.mem_add64(rel, wide);
        }
        let (u, t) = (self.s.u32(), self.mem_u64t());
        let end = self.mem_u64c(4 * u64::from(len));
        let two = self.mem_u64c(2);
        let zero = self.uc(0);
        let p = self.s.ptr(STORAGE_PRIVATE, u);
        let mut words = Vec::new();
        for k in 0..bits / 32 {
            let step = self.mem_u64c(u64::from(4 * k));
            let at = self.mem_add64(rel, step);
            let ok = self.icmp(op::U_LESS_THAN, at, end);
            let dw = self.o(op::SHIFT_RIGHT_LOGICAL, t, &[at, two]);
            let idx = self.o(op::U_CONVERT, u, &[dw]);
            let idx = self.sel(u, ok, idx, zero);
            let ptr = self.o(op::ACCESS_CHAIN, p, &[var, idx]);
            let w = self.o(op::LOAD, u, &[ptr]);
            words.push(self.sel(u, ok, w, zero));
        }
        self.mem_from_words(&words, ty)
    }

    // ---- descriptor words
}
