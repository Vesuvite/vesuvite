use super::*;
use vesuvite_gpu_abi::view_record::NULL_SLOT;

pub(super) fn constant_reads(c: &Ctx) -> Vec<(u8, u32, u32, u32)> {
    let mut reads: FxMap<(u8, u32), (u32, u32)> = FxMap::default();
    for (i, v) in c.m.values.iter().enumerate() {
        let Op::Mem(a) = &v.op else { continue };
        let (true, MemOp::Load, Some(d), &Address::Offset { index, offset, soffset, constant }) =
            (c.live[i], a.op, a.descriptor, &a.address)
        else {
            continue;
        };
        let Op::Descriptor(ResourceProvenance::Table { slot, kind, index: at, .. }) = c.value(d).op else { continue };
        let typed = a.format.is_some() || c.value(d).ty == Ty::Desc(DescKind::TypedBuffer);
        let constant_view = match a.space {
            MemSpace::Scalar => kind != ResourceType::Srv,
            MemSpace::Buffer => kind == ResourceType::Cbv && !typed,
            _ => false,
        };
        let Some(dword) = c.mem_literal(at).and_then(|e| e.checked_mul(TABLE_ENTRY_DWORDS)) else {
            continue;
        };
        if !constant_view {
            continue;
        }
        let start = [offset, soffset].into_iter().flatten().try_fold(u32::try_from(constant).ok(), |sum, x| {
            match c.value(x).op {
                Op::Bits(k) => Some(sum.and_then(|s| s.checked_add(u32::try_from(k).ok()?))),
                _ => None,
            }
        });
        let e = reads.entry((slot, dword)).or_insert((0, 0));
        match start.flatten().filter(|_| index.is_none() && a.space == MemSpace::Scalar) {
            Some(start) => e.0 = e.0.max(start.saturating_add(Ctx::mem_extent(a, None).0)),
            None => e.1 += 1,
        }
    }
    let mut out: Vec<_> = reads.into_iter().map(|((slot, dword), (end, computed))| (slot, dword, end, computed)).collect();
    out.sort_unstable_by_key(|&(slot, dword, ..)| (slot, dword));
    out
}

impl Ctx<'_> {
    pub(in crate::v2::emit_spirv) fn desc_word(&mut self, desc: ValueId, word: DescWord) -> R<u32> {
        let u = self.s.u32();
        match (word, self.desc_repr(desc)) {
            (DescWord::BufferAddress(0 | 1) | DescWord::BufferRecords, Some(DescRepr::Bda)) => {
                Err(no("unlowered BDA descriptor word in emit_spirv"))
            }
            (DescWord::BufferAddress(0 | 1), Some(DescRepr::Slot)) => {
                Err(no("buffer address of a heap or dynamically indexed view"))
            }
            (DescWord::BufferRecords, Some(DescRepr::Slot)) => {
                let Op::Host(HostOp::BindHandle { slot: slot_v, key: HandleKey::TypedBuffer { .. } }) =
                    self.value(desc).op
                else {
                    return Err(no("unlowered buffer records descriptor word in emit_spirv"));
                };
                let h = self.val(desc);
                self.s.cap(cap::IMAGE_QUERY);
                let records = self.o(op::IMAGE_QUERY_SIZE, u, &[h]);
                let slot = self.val(slot_v);
                let valid = self.mem_view_bound(slot);
                let zero = self.uc(0);
                Ok(self.sel(u, valid, records, zero))
            }
            (DescWord::Image(n @ 1..=4), Some(DescRepr::Slot)) => {
                let key = (desc, self.f.label);
                let words = match self.mem.tsharps.get(&key) {
                    Some(&w) => w,
                    None => {
                        let w = self.mem_tsharp(desc)?;
                        self.mem.tsharps.insert(key, w);
                        w
                    }
                };
                Ok(words[usize::from(n) - 1])
            }
            _ => Err(no("descriptor word of this descriptor kind")),
        }
    }

    pub(super) fn mem_derivatives(&self) -> bool {
        self.m.stage == crate::HwStage::Ps || super::super::modes::compute_derivatives(self)
    }

    pub(super) fn mem_view_bound(&mut self, slot: u32) -> u32 {
        // The null view's twin is null as well.
        let null = self.uc(NULL_SLOT + 1);
        self.icmp(op::U_GREATER_THAN, slot, null)
    }

    fn mem_tsharp(&mut self, desc: ValueId) -> R<[u32; 4]> {
        let Ty::Desc(DescKind::Image(shape)) = self.value(desc).ty else {
            return Err(no("T# words of a non-image descriptor"));
        };
        let dim = spv_dim(shape.dim);
        let (arrayed, ms) = (shape.arrayed, shape.msaa);
        let (slot, storage, h) = match self.value(desc).op {
            Op::Host(HostOp::BindHandle { slot: slot_v, key: HandleKey::Image { storage, .. } }) => {
                (self.val(slot_v), storage, self.val(desc))
            }
            _ => return Err(no("unlowered image descriptor word in emit_spirv")),
        };
        self.s.cap(cap::IMAGE_QUERY);
        let u = self.s.u32();
        let comps = match (dim, arrayed) {
            (0, false) => 1,
            (0, true) | (1 | 3, false) => 2,
            _ => 3,
        };
        let size_ty = if comps == 1 { u } else { self.s.uvec(comps) };
        let one = self.uc(1);
        let (size, levels) = if storage || ms {
            (self.o(op::IMAGE_QUERY_SIZE, size_ty, &[h]), one)
        } else {
            let lod = self.uc(0);
            let size = self.o(op::IMAGE_QUERY_SIZE_LOD, size_ty, &[h, lod]);
            (size, self.o(op::IMAGE_QUERY_LEVELS, u, &[h]))
        };
        let ext = |c: &mut Self, i: u32| if comps == 1 { size } else { c.o(op::COMPOSITE_EXTRACT, u, &[size, i]) };
        let w = ext(self, 0);
        let (hgt, depth) = match (dim, arrayed) {
            (0, false) => (one, one),
            (0, true) => (one, ext(self, 1)),
            (1 | 3, false) => (ext(self, 1), one),
            _ => (ext(self, 1), ext(self, 2)),
        };
        let minus_one = |c: &mut Self, x: u32, mask: u32| {
            let at_least = c.g(glsl::U_MAX, u, &[x, one]);
            let f = c.uop(op::I_SUB, at_least, one);
            let m = c.uc(mask);
            c.uop(op::BITWISE_AND, f, m)
        };
        let wf = minus_one(self, w, TS_WIDTH_MASK);
        let hf = minus_one(self, hgt, TS_HEIGHT_MASK);
        let df = minus_one(self, depth, TS_DEPTH_MASK);
        let lf = minus_one(self, levels, TS_LEVEL_MASK);
        let hw_type = match (shape.dim, arrayed, ms) {
            (ImageDim::D1, false, _) => 8,
            (ImageDim::D1, true, _) => 12,
            (ImageDim::D2, false, false) => 9,
            (ImageDim::D2, true, false) => 13,
            (ImageDim::D2, false, true) => 14,
            (ImageDim::D2, true, true) => 15,
            (ImageDim::D3, ..) => 10,
            (ImageDim::Cube, ..) => 11,
        };
        let sh = |c: &mut Self, x: u32, by: u32| {
            let k = c.uc(by);
            c.uop(op::SHIFT_LEFT_LOGICAL, x, k)
        };
        let d1 = sh(self, wf, TS_WIDTH_LO_SHIFT);
        let two = self.uc(2);
        let w_hi = self.uop(op::SHIFT_RIGHT_LOGICAL, wf, two);
        let h_at = sh(self, hf, TS_HEIGHT_SHIFT);
        let d2 = self.uop(op::BITWISE_OR, w_hi, h_at);
        let l_at = sh(self, lf, TS_LAST_LEVEL_SHIFT);
        let base = self.uc(TS_DST_SEL_XYZW | hw_type << TS_TYPE_SHIFT);
        let d3 = self.uop(op::BITWISE_OR, base, l_at);
        let bound = self.mem_view_bound(slot);
        let zero = self.uc(0);
        let sized = self.icmp(op::I_NOT_EQUAL, w, zero);
        let valid = self.band(bound, sized);
        Ok([d1, d2, d3, df].map(|x| self.sel(u, valid, x, zero)))
    }
}
