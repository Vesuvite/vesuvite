use super::*;

impl Ctx<'_> {
    pub(super) fn mem_u64t(&mut self) -> u32 {
        self.s.ty(TypeKey::Int(64, false))
    }

    pub(in crate::v2::emit_spirv) fn mem_u64c(&mut self, v: u64) -> u32 {
        let t = self.mem_u64t();
        self.s.constant(t, &[v as u32, (v >> 32) as u32])
    }

    pub(super) fn mem_zext64(&mut self, x: u32) -> u32 {
        let t = self.mem_u64t();
        self.o(op::U_CONVERT, t, &[x])
    }

    pub(in crate::v2::emit_spirv) fn mem_add64(&mut self, a: u32, b: u32) -> u32 {
        let t = self.mem_u64t();
        self.o(op::I_ADD, t, &[a, b])
    }

    pub(super) fn mem_add(&mut self, a: u32, b: u32) -> u32 {
        self.uop(op::I_ADD, a, b)
    }

    pub(super) fn mem_addc(&mut self, a: u32, k: u32) -> u32 {
        if k == 0 {
            return a;
        }
        let kc = self.uc(k);
        self.mem_add(a, kc)
    }

    pub(super) fn mem_shr_u32(&mut self, a: u32, shift: u32) -> u32 {
        let sh = self.uc(shift);
        self.uop(op::SHIFT_RIGHT_LOGICAL, a, sh)
    }

    pub(super) fn mem_icmp(&mut self, opcode: u16, a: u32, b: u32) -> u32 {
        self.icmp(opcode, a, b)
    }

    pub(super) fn mem_band(&mut self, a: u32, b: u32) -> u32 {
        self.band(a, b)
    }

    pub(super) fn mem_sel_u32(&mut self, cond: u32, yes: u32, no: u32) -> u32 {
        let u = self.s.u32();
        self.sel(u, cond, yes, no)
    }

    pub(in crate::v2::emit_spirv) fn mem_in_pre<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        if self.mem.in_pre {
            return f(self);
        }
        self.mem.in_pre = true;
        std::mem::swap(&mut self.f, &mut self.pre);
        let prev_slice = self.f.slice;
        self.f.slice = 0;
        let r = f(self);
        self.f.slice = prev_slice;
        std::mem::swap(&mut self.f, &mut self.pre);
        self.mem.in_pre = false;
        r
    }

    pub(super) fn mem_psb_ptr(&mut self, pointee: u32, addr: u32) -> u32 {
        let p = self.s.ptr(storage::PHYSICAL_STORAGE_BUFFER, pointee);
        self.o(op::CONVERT_U_TO_PTR, p, &[addr])
    }

    pub(in crate::v2::emit_spirv) fn mem_psb_load(&mut self, ty: u32, addr: u32, align: u32) -> u32 {
        let p = self.mem_psb_ptr(ty, addr);
        self.o(op::LOAD, ty, &[p, MEMORY_ALIGNED, align])
    }

    /// [`Self::mem_psb_load`] of memory nothing writes while a shader runs, promised to the driver.
    pub(super) fn mem_readonly_load(&mut self, ty: u32, addr: u32, align: u32) -> u32 {
        let p = self.mem_readonly_ptr(ty, addr);
        self.o(op::LOAD, ty, &[p, MEMORY_ALIGNED, align])
    }

    /// The block holds one value: behind a run-time array NVIDIA ignores `NonWritable`.
    pub(super) fn mem_readonly_ptr(&mut self, ty: u32, addr: u32) -> u32 {
        let block = self.s.ty(TypeKey::RoBlock(vec![ty]));
        let (block, zero) = (self.mem_psb_ptr(block, addr), self.uc(0));
        let p = self.s.ptr(storage::PHYSICAL_STORAGE_BUFFER, ty);
        self.o(op::ACCESS_CHAIN, p, &[block, zero])
    }

    pub(super) fn mem_checked(
        &mut self,
        ok: u32,
        ty: Option<u32>,
        sentinel: Option<u32>,
        body: impl FnOnce(&mut Self) -> R<Option<u32>>,
    ) -> R<Option<u32>> {
        let header = self.f.label;
        let (then, merge) = (self.s.id(), self.s.id());
        self.f.raw(op::SELECTION_MERGE, &[merge, 0]);
        self.f.raw(op::BRANCH_CONDITIONAL, &[ok, then, merge]);
        self.f.label(then);
        let prev_phi = self.mem.in_phi_merge;
        if ty.is_some() {
            self.mem.in_phi_merge = true;
        }
        let r = body(self);
        self.mem.in_phi_merge = prev_phi;
        let r = r?;
        let tail = self.f.label;
        self.f.raw(op::BRANCH, &[merge]);
        self.f.label(merge);
        Ok(match (ty, r) {
            (Some(t), Some(id)) => {
                let s = sentinel.unwrap_or_else(|| self.s.null(t));
                let phi = self.o(op::PHI, t, &[id, tail, s, header]);
                if self.s.is_zero(s) {
                    self.note_zero_when_false(phi, ok);
                }
                Some(phi)
            }
            _ => None,
        })
    }
}
