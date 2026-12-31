use super::super::super::ir::ValueId;
use super::super::types::{TypeKey, op};
use super::super::Ctx;
use super::CompositeElems;

fn set_u32(table: &mut Vec<u32>, id: u32, val: u32) {
    let i = id as usize;
    if table.len() <= i {
        table.resize(i + 1, 0);
    }
    table[i] = val;
}

fn get_u32(table: &[u32], id: u32) -> Option<u32> {
    table.get(id as usize).copied().filter(|&v| v != 0)
}

impl Ctx<'_> {
    /// Record the SPIR-V type of an id built outside `o`/`g`, so casts of it can fold back.
    pub(in crate::v2::emit_spirv) fn note_ty(&mut self, id: u32, ty: u32) {
        set_u32(&mut self.casts.ty_of, id, ty);
    }

    fn set_src(&mut self, id: u32, src: u32, src_ty: u32) {
        let i = id as usize;
        if self.casts.src_of.len() <= i {
            self.casts.src_of.resize(i + 1, (0, 0));
        }
        self.casts.src_of[i] = (src, src_ty);
    }

    pub(super) fn src_of(&self, id: u32) -> Option<(u32, u32)> {
        self.casts.src_of.get(id as usize).copied().filter(|&(s, _)| s != 0)
    }

    pub(in crate::v2::emit_spirv) fn note_slice(&mut self, id: u32, slice: u8) {
        if slice != 0 {
            let i = id as usize;
            if self.casts.id_slice.len() <= i {
                self.casts.id_slice.resize(i + 1, 0);
            }
            self.casts.id_slice[i] = slice;
        }
    }

    pub(super) fn id_slice(&self, id: u32) -> u8 {
        self.casts.id_slice.get(id as usize).copied().unwrap_or(0)
    }

    pub(super) fn same_slice(&self, id: u32) -> bool {
        self.f.slice == 0 || self.id_slice(id) == self.f.slice
    }

    pub(in crate::v2::emit_spirv) fn note_zero_when_false(&mut self, id: u32, pred: u32) {
        set_u32(&mut self.casts.zero_when_false, id, pred);
    }

    pub(in crate::v2::emit_spirv) fn zero_pred_of(&self, id: u32) -> Option<u32> {
        get_u32(&self.casts.zero_when_false, id)
    }

    pub fn o(&mut self, opcode: u16, ty: u32, args: &[u32]) -> u32 {
        let id = self.f.op(&mut self.s, opcode, ty, args);
        set_u32(&mut self.casts.ty_of, id, ty);
        self.note_slice(id, self.f.slice);
        if opcode == op::LOGICAL_NOT && args.len() == 1 {
            set_u32(&mut self.casts.not_of, id, args[0]);
        }
        id
    }

    pub fn g(&mut self, f: u32, ty: u32, args: &[u32]) -> u32 {
        let id = self.f.ext(&mut self.s, ty, f, args);
        set_u32(&mut self.casts.ty_of, id, ty);
        self.note_slice(id, self.f.slice);
        id
    }

    pub fn uc(&mut self, v: u32) -> u32 {
        let id = self.s.uc(v);
        self.casts.lit.insert(id, v);
        id
    }

    pub fn sel(&mut self, ty: u32, c: u32, a: u32, b: u32) -> u32 {
        if self.plan.host().model != super::super::WaveModel::LanePairs {
            if let Some(cond) = self.s.bool_const(c) {
                return if cond { a } else { b };
            }
            if self.s.is_zero(c) {
                return b;
            }
            if a == b {
                return a;
            }
            if self.s.is_zero(b) && self.zero_pred_of(a) == Some(c) {
                return a;
            }
            if self.s.is_zero(a)
                && let Some(p) = self.zero_pred_of(b)
                && get_u32(&self.casts.not_of, c) == Some(p)
            {
                return b;
            }
        }
        let r = self.o(op::SELECT, ty, &[c, a, b]);
        if self.s.is_zero(b) {
            self.note_zero_when_false(r, c);
        }
        r
    }

    pub fn bin(&mut self, opcode: u16, ty: u32, a: u32, b: u32) -> u32 {
        self.o(opcode, ty, &[a, b])
    }

    pub fn band(&mut self, a: u32, b: u32) -> u32 {
        let t = self.s.bool();
        self.bin(op::LOGICAL_AND, t, a, b)
    }

    pub fn bor(&mut self, a: u32, b: u32) -> u32 {
        let t = self.s.bool();
        self.bin(op::LOGICAL_OR, t, a, b)
    }

    pub fn bnot(&mut self, a: u32) -> u32 {
        let t = self.s.bool();
        self.o(op::LOGICAL_NOT, t, &[a])
    }

    /// Integer compare producing a bool.
    pub fn icmp(&mut self, opcode: u16, a: u32, b: u32) -> u32 {
        let t = self.s.bool();
        self.bin(opcode, t, a, b)
    }

    pub fn uop(&mut self, opcode: u16, a: u32, b: u32) -> u32 {
        let t = self.s.u32();
        self.bin(opcode, t, a, b)
    }

    /// `OpBitcast`, folding round trips to the source and reusing an earlier cast in the same block.
    pub fn bitcast(&mut self, ty: u32, x: u32) -> u32 {
        let zpred = self.zero_pred_of(x);
        if let Some((src, src_ty)) = self.src_of(x)
            && src_ty == ty
        {
            if let Some(p) = zpred {
                self.note_zero_when_false(src, p);
            }
            return src;
        }
        if get_u32(&self.casts.ty_of, x) == Some(ty) {
            return x;
        }
        if self.is_word32(ty)
            && let Some(v) = self.literal(x)
        {
            let r = self.s.constant(ty, &[v]);
            self.casts.lit.insert(r, v);
            set_u32(&mut self.casts.ty_of, r, ty);
            return r;
        }
        let key = (self.f.label, self.mem.in_pre, x, ty, self.f.slice);
        if key.0 != 0
            && let Some(&r) = self.casts.memo.get(&key)
        {
            if let Some(p) = zpred {
                self.note_zero_when_false(r, p);
            }
            return r;
        }
        let r = self.o(op::BITCAST, ty, &[x]);
        if key.0 != 0 {
            self.casts.memo.insert(key, r);
        }
        if let Some(src_ty) = get_u32(&self.casts.ty_of, x) {
            self.set_src(r, x, src_ty);
        }
        if let Some(p) = zpred {
            self.note_zero_when_false(r, p);
        }
        r
    }

    /// The word of 32-bit scalar constant `id`, indexing constants minted outside [`Self::uc`] as they appear.
    pub(in crate::v2::emit_spirv) fn literal(&mut self, id: u32) -> Option<u32> {
        if let Some(&w) = self.casts.lit.get(&id) {
            return Some(w);
        }
        let mut found = Vec::new();
        let g = &self.s.globals;
        let mut i = self.casts.scanned.min(g.len());
        while i < g.len() {
            let n = ((g[i] >> 16) as usize).max(1);
            if g[i] as u16 == op::CONSTANT && n == 4 && i + 3 < g.len() {
                found.push((g[i + 1], g[i + 2], g[i + 3]));
            }
            i += n;
        }
        self.casts.scanned = i;
        for (ty, k, w) in found {
            if self.is_word32(ty) {
                self.casts.lit.insert(k, w);
            }
        }
        self.casts.lit.get(&id).copied()
    }

    /// Emit `OpCompositeConstruct` and record its scalar elements so later extracts reuse them directly.
    pub(in crate::v2::emit_spirv) fn composite_construct(&mut self, ty: u32, parts: Vec<u32>) -> u32 {
        self.composite_construct_opt(ty, parts, false)
    }

    /// Record scalar elements for later extracts, skipping `OpCompositeConstruct` when `skip_emit` holds and every element matches the active slice.
    pub(in crate::v2::emit_spirv) fn composite_construct_opt(
        &mut self,
        ty: u32,
        parts: Vec<u32>,
        skip_emit: bool,
    ) -> u32 {
        let elem_ty = match self.s.key(ty) {
            Some(&TypeKey::Vector(e, n)) if parts.len() == n as usize => Some(e),
            Some(&TypeKey::Array(e, _, _)) if !parts.is_empty() => Some(e),
            _ => None,
        };
        let can_skip = skip_emit
            && elem_ty.is_some()
            && (self.f.slice == 0 || parts.iter().all(|&p| self.id_slice(p) == self.f.slice));
        if let Some(e) = elem_ty
            && can_skip
        {
            let id = self.s.id();
            self.note_ty(id, ty);
            self.note_slice(id, self.f.slice);
            self.casts.composite_elems.insert(
                id,
                CompositeElems {
                    elem_ty: e,
                    ty,
                    parts,
                    virtual_only: true,
                },
            );
            return id;
        }
        let id = self.o(op::COMPOSITE_CONSTRUCT, ty, &parts);
        if let Some(e) = elem_ty {
            self.casts.composite_elems.insert(
                id,
                CompositeElems {
                    elem_ty: e,
                    ty,
                    parts,
                    virtual_only: false,
                },
            );
        }
        id
    }

    /// Materialize a virtual extract-only composite if a forward placeholder ever requires a real SPIR-V id.
    pub(super) fn materialize_if_virtual(&mut self, id: u32) -> u32 {
        let Some(entry) = self.casts.composite_elems.get(&id) else {
            return id;
        };
        if !entry.virtual_only {
            return id;
        }
        let (elem_ty, ty, parts) = (entry.elem_ty, entry.ty, entry.parts.clone());
        let real = self.o(op::COMPOSITE_CONSTRUCT, ty, &parts);
        self.casts.composite_elems.insert(
            real,
            CompositeElems {
                elem_ty,
                ty,
                parts,
                virtual_only: false,
            },
        );
        real
    }

    pub(in crate::v2::emit_spirv) fn composite_elem(&self, composite: u32, elem_ty: u32, index: usize) -> Option<u32> {
        let elem = self
            .casts
            .composite_elems
            .get(&composite)
            .filter(|e| e.elem_ty == elem_ty)
            .and_then(|e| e.parts.get(index).copied())?;
        let cs = self.id_slice(composite);
        if cs != 0 && self.id_slice(elem) != cs {
            return None;
        }
        Some(elem)
    }

    /// `OpPhi` operands of forward placeholder `r` cover every read of it, so patching them leaves no stale reference.
    pub(in crate::v2::emit_spirv) fn phi_only_placeholder(&self, ids: &super::super::ids::ValueIds, r: u32) -> bool {
        let reads = ids.forward_reads(r);
        reads > 0 && reads == self.f.phi_val_refs(r)
    }

    pub(in crate::v2::emit_spirv) fn elide_phi_placeholder(&mut self, v: ValueId, placeholder: u32, replacement: u32) -> bool {
        if !self.phi_only_placeholder(&self.vals, placeholder) {
            return false;
        }
        self.f.patch_phi_val(placeholder, replacement);
        self.vals.rebind(v, replacement);
        self.vals.define(v, replacement);
        true
    }
}
