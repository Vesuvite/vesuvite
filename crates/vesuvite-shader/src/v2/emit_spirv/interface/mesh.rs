use super::super::types::{BARRIER_SEMANTICS, SCOPE_WORKGROUP, TypeKey, builtin, cap, glsl, op, storage};
use super::super::{Ctx, R, no, refuse_at};
use super::varyings::Carrier;
use super::{
    BUILTIN_CULL_PRIMITIVE_EXT, BUILTIN_PRIMITIVE_LINE_INDICES_EXT,
    BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT, DEC_PER_PRIMITIVE_EXT, FrameCounts, MeshOut, OP_ATOMIC_STORE,
    OP_SET_MESH_OUTPUTS_EXT, OutKey, PRIM_INDEX_MASK, PRIM_INDEX_STRIDE, PRIM_NULL,
    block_runs_once,
};
use crate::{HwStage, RootType};
use crate::v2::contracts::{HOST_QUAD_MASK, WaveModel};
use crate::v2::ir::{ExportFormat, IoOp, Op, UserDataEntry, ValueId, Varying};
use crate::v2::schedule::{multi_wave_mesh, uniform_exit};

impl Ctx<'_> {
    /// Guest-logical invocations in the workgroup.
    fn group_lanes(&self, at: usize) -> R<u32> {
        Ok(self.logical_size(at)?.iter().product())
    }

    /// The export slot of this invocation: hardware lane `n` of the group writes vertex and primitive `n`.
    pub(super) fn mesh_slot(&mut self, slot: Option<ValueId>, at: usize) -> R<(u32, u32, u32, u8)> {
        let (max_v, max_p, topology) = self
            .io
            .mesh
            .ok_or_else(|| refuse_at(at, "mesh export without output maxima"))?;
        if !self.io.mesh_counts {
            return Err(refuse_at(at, "mesh export before its output allocation"));
        }
        let slot = match slot {
            Some(s) => self.val(s),
            None => self.logical_index_half(0),
        };
        Ok((slot, max_v, max_p, topology))
    }

    /// Run `body` where `slot` is allocated: below a single-wave entry's dynamic count, below a framed entry's maxima.
    pub(super) fn allocated(
        &mut self,
        at: usize,
        slot: u32,
        out: MeshOut,
        prechecked: bool,
        body: impl FnOnce(&mut Self) -> R<()>,
    ) -> R<()> {
        let (max_v, max_p, _) = self.io.mesh.ok_or_else(|| refuse_at(at, "mesh export without output maxima"))?;
        match self.io.mesh_allocated {
            Some(counts) => {
                let count = self.mesh_count(counts[out as usize]);
                let ok = self.icmp(op::U_LESS_THAN, slot, count);
                self.when(ok, body)
            }
            None if prechecked => body(self),
            None => self.below(at, slot, if out == MeshOut::Vertex { max_v } else { max_p }, body),
        }
    }

    /// The allocated count a single-wave mesh entry keeps in `var`.
    fn mesh_count(&mut self, var: u32) -> u32 {
        let u = self.s.u32();
        self.o(op::LOAD, u, &[var])
    }

    /// Run `body` where `index < limit`; no selection when the group never reaches `limit`.
    pub(super) fn below(
        &mut self,
        at: usize,
        index: u32,
        limit: u32,
        body: impl FnOnce(&mut Self) -> R<()>,
    ) -> R<()> {
        if self.group_lanes(at)? <= limit {
            return body(self);
        }
        let k = self.uc(limit);
        let ok = self.icmp(op::U_LESS_THAN, index, k);
        self.when(ok, body)
    }

    /// An output builtin array of `len` elements of `elem`.
    pub(super) fn mesh_array(&mut self, b: u32, elem: u32, len: u32) -> u32 {
        let n = self.s.uc(len);
        let arr = self.s.ty(TypeKey::Array(elem, n, None));
        self.output_var(OutKey::Builtin(b), arr)
    }

    /// The primitive index array of `topology`: `(variable, corner vector type, corners)`.
    fn prim_indices(&mut self, topology: u8, max_p: u32) -> (u32, u32, u32) {
        let (b, corners) = if topology == 1 {
            (BUILTIN_PRIMITIVE_LINE_INDICES_EXT, 2)
        } else {
            (BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT, 3)
        };
        let u = self.s.u32();
        let corner_ty = self.s.vec(u, corners);
        (self.mesh_array(b, corner_ty, max_p), corner_ty, corners)
    }

    /// The per-primitive `CullPrimitiveEXT` array.
    fn cull_var(&mut self, max_p: u32) -> u32 {
        let fresh = !self.io.outputs.contains_key(&OutKey::Builtin(BUILTIN_CULL_PRIMITIVE_EXT));
        let b = self.s.bool();
        let cull = self.mesh_array(BUILTIN_CULL_PRIMITIVE_EXT, b, max_p);
        if fresh {
            self.s.decorate(cull, DEC_PER_PRIMITIVE_EXT, &[]);
        }
        cull
    }

    /// Run `body` where `cond` holds, in one selection.
    pub(in crate::v2::emit_spirv) fn when(&mut self, cond: u32, body: impl FnOnce(&mut Self) -> R<()>) -> R<()> {
        let (then, merge) = (self.s.id(), self.s.id());
        self.f.raw(op::SELECTION_MERGE, &[merge, 0]);
        self.f.raw(op::BRANCH_CONDITIONAL, &[cond, then, merge]);
        self.f.label(then);
        body(self)?;
        self.f.raw(op::BRANCH, &[merge]);
        self.f.label(merge);
        Ok(())
    }

    /// Primitive slots `j ≡ logical index (mod group)` of each half, as `(j, needs j < max_p guard, exporting half)`.
    fn owned_prims(&mut self, group: u32, max_p: u32) -> Vec<(u32, bool, Option<u8>)> {
        let halves: &[u8] = if self.plan.host().model == WaveModel::LanePairs {
            &[0, 1]
        } else {
            &[0]
        };
        let mut out = Vec::new();
        for &half in halves {
            let i = self.logical_index_half(half);
            for k in 0..max_p.div_ceil(group) {
                let j = if k == 0 {
                    i
                } else {
                    let step = self.uc(k * group);
                    self.uop(op::I_ADD, i, step)
                };
                out.push((j, (k + 1) * group > max_p, (k == 0).then_some(half)));
            }
        }
        out
    }

    /// The entry block's stage prologue, before any step: the pixel quad-mask demote or the multi-wave mesh frame.
    pub(in crate::v2::emit_spirv) fn entry_prologue(&mut self) -> R<()> {
        match self.m.stage {
            HwStage::Ps => {
                // Unmasked entries pass the same checks, so admitting one admits its quad variant.
                self.takes_quad_mask().map_err(no)?;
                if self.plan.options().quad_mask { self.quad_mask_prologue() } else { Ok(()) }
            }
            HwStage::Ms => {
                self.lds_zero_init_prologue()?;
                self.mesh_entry()
            }
            HwStage::Cs => self.lds_zero_init_prologue(),
            _ => Ok(()),
        }
    }

    /// Every way `quad_mask_prologue` refuses.
    fn takes_quad_mask(&self) -> Result<(), &'static str> {
        if self.plan.host().model == WaveModel::LanePairs {
            return Err("quad-mask prologue under lane pairs");
        }
        if self.io.helper.is_some() || self.io.entry_exec.is_some() || !self.f.words.is_empty() {
            return Err("quad-mask prologue after the entry began");
        }
        // The mask is the word behind the layout, and a word's index is a byte.
        if self.m.interface.user_data.iter().any(|u| u.index >= u32::from(u8::MAX)) {
            return Err("host word past the user data");
        }
        Ok(())
    }

    /// Demote lanes whose host quad-mask bit `(x & 1) | (y & 1) << 1` is clear, ahead of every helper-status read.
    fn quad_mask_prologue(&mut self) -> R<()> {
        let mask = self.user_word(Some(UserDataEntry { index: 0, slot: 0, root: RootType::Other(HOST_QUAD_MASK), dword: 0 })).map_err(no)?;
        let (f, u, b) = (self.s.f32(), self.s.u32(), self.s.bool());
        let f4 = self.s.vec(f, 4);
        let fc = self.builtin(builtin::FRAG_COORD, f4, 0, false);
        let (zero, one) = (self.s.uc(0), self.s.uc(1));
        let low_bit = |c: &mut Self, k: u32| {
            let x = c.pre.op(&mut c.s, op::COMPOSITE_EXTRACT, f, &[fc, k]);
            let x = c.pre.op(&mut c.s, op::CONVERT_F_TO_U, u, &[x]);
            c.pre.op(&mut c.s, op::BITWISE_AND, u, &[x, one])
        };
        let px = low_bit(self, 0);
        let py = low_bit(self, 1);
        let py = self.pre.op(&mut self.s, op::SHIFT_LEFT_LOGICAL, u, &[py, one]);
        let bit = self.pre.op(&mut self.s, op::BITWISE_OR, u, &[px, py]);
        let shifted = self.pre.op(&mut self.s, op::SHIFT_RIGHT_LOGICAL, u, &[mask, bit]);
        let keep = self.pre.op(&mut self.s, op::BITWISE_AND, u, &[shifted, one]);
        let kill = self.pre.op(&mut self.s, op::I_EQUAL, b, &[keep, zero]);
        self.s.cap(cap::DEMOTE_TO_HELPER_INVOCATION);
        let (body, merge) = (self.s.id(), self.s.id());
        self.pre.raw(op::SELECTION_MERGE, &[merge, 0]);
        self.pre.raw(op::BRANCH_CONDITIONAL, &[kill, body, merge]);
        self.pre.label(body);
        self.pre.raw(op::DEMOTE_TO_HELPER_INVOCATION, &[]);
        self.pre.raw(op::BRANCH, &[merge]);
        self.pre.label(merge);
        self.f.label = merge;
        Ok(())
    }

    /// Mesh entry: a multi-wave group allocates its maxima, culls owned primitives, zeroes the shared counts, then one
    /// barrier; a single-wave one without `GsAllocReq` allocates the maxima and culls owned primitives, as v1 does.
    fn mesh_entry(&mut self) -> R<()> {
        let framed = multi_wave_mesh(self.m);
        if !framed {
            let allocates = self.m.values.iter().any(|v| matches!(&v.op, Op::Io(io) if matches!(io.op, IoOp::GsAllocReq { .. })));
            return if allocates { Ok(()) } else { self.allocate_maxima(false) };
        }
        if uniform_exit(self.m).is_none() {
            return Err(no("multi-wave mesh exit not reached by every invocation"));
        }
        if self.plan.host().model == WaveModel::Threads {
            self.allocate_maxima(true)?;
            let counts = [(); 2].map(|()| self.zeroed_u32());
            self.io.frame_counts = Some(FrameCounts::Own(counts));
            self.layout.thread_counts = Some(counts);
            return Ok(());
        }
        if self.group_lanes(0)? % self.m.guest.lanes() != 0 {
            return Err(no("multi-wave mesh group of partial waves"));
        }
        self.allocate_maxima(true)?;
        let u = self.s.u32();
        let counts = [(); 2].map(|_| self.s.global(storage::WORKGROUP, u));
        self.io.frame_counts = Some(FrameCounts::Shared(counts));
        let p = self.builtin_u32(builtin::LOCAL_INVOCATION_INDEX);
        let zero = self.uc(0);
        let first = self.icmp(op::I_EQUAL, p, zero);
        let (scope, relaxed) = (self.uc(SCOPE_WORKGROUP), self.uc(0));
        self.when(first, |c| {
            for count in counts {
                c.f.raw(OP_ATOMIC_STORE, &[count, scope, relaxed, zero]);
            }
            Ok(())
        })?;
        let sem = self.uc(BARRIER_SEMANTICS);
        self.f.raw(op::CONTROL_BARRIER, &[scope, scope, sem]);
        Ok(())
    }

    /// `OpSetMeshOutputsEXT` of the maxima, then every owned primitive slot culled; `framed` tracks each half's top corner.
    fn allocate_maxima(&mut self, framed: bool) -> R<()> {
        let group = self.group_lanes(0)?;
        let (max_v, max_p, topology) = self.io.mesh.ok_or_else(|| no("mesh output maxima not carried by the module"))?;
        let (mv, mp) = (self.uc(max_v), self.uc(max_p));
        self.f.raw(OP_SET_MESH_OUTPUTS_EXT, &[mv, mp]);
        self.io.mesh_counts = true;
        let (indices, corner_ty, _) = self.prim_indices(topology, max_p);
        let cull = self.cull_var(max_p);
        let (no_corners, culled) = (self.s.null(corner_ty), self.s.bc(true));
        for (j, guard, half) in self.owned_prims(group, max_p) {
            if let Some(half) = half.filter(|_| framed) {
                let top = self.zeroed_u32();
                self.io.frame_corners.push((half, top));
            }
            let init = |c: &mut Self| {
                let pv = c.s.ptr(storage::OUTPUT, corner_ty);
                let at_v = c.o(op::ACCESS_CHAIN, pv, &[indices, j]);
                c.f.raw(op::STORE, &[at_v, no_corners]);
                let bool_ty = c.s.bool();
                let pb = c.s.ptr(storage::OUTPUT, bool_ty);
                let at_c = c.o(op::ACCESS_CHAIN, pb, &[cull, j]);
                c.f.raw(op::STORE, &[at_c, culled]);
                Ok(())
            };
            if guard {
                let ok = self.icmp(op::U_LESS_THAN, j, mp);
                self.when(ok, init)?;
            } else {
                init(self)?;
            }
        }
        Ok(())
    }

    /// Multi-wave mesh exit: one barrier after every wave's exports, then cull owned primitives past the primitive count
    /// or indexing a vertex past the vertex count (all of them when it is 0, VUID-07118).
    pub(in crate::v2::emit_spirv) fn mesh_exit(&mut self) -> R<()> {
        let Some(counts) = self.io.frame_counts else {
            return Ok(());
        };
        let (_, max_p, _) = self.io.mesh.ok_or_else(|| no("mesh output maxima not carried by the module"))?;
        let group = self.group_lanes(0)?;
        let (u, b) = (self.s.u32(), self.s.bool());
        let (scope, relaxed, sem) = (self.uc(SCOPE_WORKGROUP), self.uc(0), self.uc(BARRIER_SEMANTICS));
        let [verts, prims] = match counts {
            FrameCounts::Shared(counts) => {
                self.f.raw(op::CONTROL_BARRIER, &[scope, scope, sem]);
                counts.map(|count| self.o(op::ATOMIC_LOAD, u, &[count, scope, relaxed]))
            }
            FrameCounts::Own(counts) => counts.map(|count| self.mesh_count(count)),
        };
        let cull = self.cull_var(max_p);
        let (culled, mp) = (self.s.bc(true), self.uc(max_p));
        for (j, guard, half) in self.owned_prims(group, max_p) {
            let top = half.and_then(|h| self.io.frame_corners.iter().find(|(l, _)| *l == h).map(|&(_, v)| v));
            let exit = |c: &mut Self| {
                let mut past = c.icmp(op::U_GREATER_THAN_EQUAL, j, prims);
                if let Some(top) = top {
                    let top = c.mesh_count(top);
                    let unallocated = c.icmp(op::U_GREATER_THAN_EQUAL, top, verts);
                    past = c.o(op::LOGICAL_OR, b, &[past, unallocated]);
                }
                c.when(past, |c| {
                    let pb = c.s.ptr(storage::OUTPUT, b);
                    let at_c = c.o(op::ACCESS_CHAIN, pb, &[cull, j]);
                    c.f.raw(op::STORE, &[at_c, culled]);
                    Ok(())
                })
            };
            if guard {
                let ok = self.icmp(op::U_LESS_THAN, j, mp);
                self.when(ok, exit)?;
            } else {
                exit(self)?;
            }
        }
        Ok(())
    }

    /// One mesh export store, recorded for the export's paired binding.
    pub(super) fn out_store(&mut self, pointer: u32, value: u32) {
        self.f.raw(op::STORE, &[pointer, value]);
        self.io.export_words.push((pointer, value));
    }

    /// `exp pos0` of a mesh lane: `Position[slot]`.
    pub(super) fn mesh_position(
        &mut self,
        at: usize,
        format: ExportFormat,
        data: &[ValueId],
        channels: u8,
        slot: Option<ValueId>,
    ) -> R<()> {
        let prechecked = slot.is_some();
        let (slot, max_v, ..) = self.mesh_slot(slot, at)?;
        let enabled: Vec<u32> = (0..4).filter(|k| channels >> k & 1 != 0).collect();
        if enabled.len() != data.len() {
            return Err(refuse_at(at, "export channels disagree with the data"));
        }
        let f = self.s.f32();
        let v4 = self.s.vec(f, 4);
        let var = self.mesh_array(builtin::POSITION, v4, max_v);
        self.allocated(at, slot, MeshOut::Vertex, prechecked, |c| {
            // Paired halves keep per-channel stores: the trace binds each export word to one half (`check_export`).
            if channels == 0xf && !prechecked {
                let mut parts = Vec::with_capacity(4);
                for (&k, &d) in enabled.iter().zip(data) {
                    parts.push(c.export_channel(at, format, Carrier::F32, k, d)?);
                }
                let value = c.o(op::COMPOSITE_CONSTRUCT, v4, &parts);
                let p = c.s.ptr(storage::OUTPUT, v4);
                let ptr = c.o(op::ACCESS_CHAIN, p, &[var, slot]);
                c.out_store(ptr, value);
                return Ok(());
            }
            let p = c.s.ptr(storage::OUTPUT, f);
            for (&k, &d) in enabled.iter().zip(data) {
                let value = c.export_channel(at, format, Carrier::F32, k, d)?;
                let kc = c.s.uc(k);
                let ptr = c.o(op::ACCESS_CHAIN, p, &[var, slot, kc]);
                c.out_store(ptr, value);
            }
            Ok(())
        })
    }

    /// The signature-row location `exp param<n>` stores to; `None` drops a dummy export nothing reads.
    pub(super) fn param_location(&self, at: usize, n: u8) -> R<Option<Varying>> {
        self.m.interface.varying(n).map_err(|why| refuse_at(at, why))
    }

    /// `exp param<n>` of a mesh lane: element `slot` of its per-vertex or per-primitive location array.
    pub(super) fn mesh_param(
        &mut self,
        at: usize,
        n: u8,
        format: ExportFormat,
        data: &[ValueId],
        channels: u8,
        slot: Option<ValueId>,
    ) -> R<()> {
        let Some(Varying { location, per_primitive, .. }) = self.param_location(at, n)? else {
            return Ok(());
        };
        let prechecked = slot.is_some();
        let (slot, max_v, max_p, _) = self.mesh_slot(slot, at)?;
        let (len, out) = if per_primitive { (max_p, MeshOut::Primitive) } else { (max_v, MeshOut::Vertex) };
        let stores = self.varying_stores(at, location, per_primitive, Some(len), data, channels)?;
        self.allocated(at, slot, out, prechecked, |c| {
            for (var, d, k, value) in stores {
                let x = c.export_channel(at, format, d.carrier, u32::from(k), value)?;
                let ptr = c.varying_ptr(var, d, Some(slot), k);
                c.out_store(ptr, x);
            }
            Ok(())
        })
    }

    /// `exp prim` of a mesh lane: vertex indices and the cull flag of primitive `slot`.
    pub(super) fn mesh_primitive(
        &mut self,
        at: usize,
        format: ExportFormat,
        data: &[ValueId],
        channels: u8,
        slot: Option<ValueId>,
        half: u8,
    ) -> R<()> {
        let prechecked = slot.is_some();
        let (slot, max_v, max_p, topology) = self.mesh_slot(slot, at)?;
        let (&[d], ExportFormat::Full32, 1) = (data, format, channels) else {
            return Err(refuse_at(at, "primitive export beyond its connectivity dword"));
        };
        let (u, bool_ty) = (self.s.u32(), self.s.bool());
        let (indices, corner_ty, corners) = self.prim_indices(topology, max_p);
        let cull = self.cull_var(max_p);
        let (src, ty) = (self.val(d), self.value(d).ty);
        let word = self.bits32(src, ty)?;
        let limit = match self.io.mesh_allocated {
            Some([vertices, _]) => self.mesh_count(vertices),
            None => {
                let written = max_v.min(self.group_lanes(at)?);
                self.uc(written)
            }
        };
        self.allocated(at, slot, MeshOut::Primitive, prechecked, |c| {
            let (null, mask, zero) = (c.uc(PRIM_NULL), c.uc(PRIM_INDEX_MASK), c.uc(0));
            let mut culled = c.icmp(op::U_GREATER_THAN_EQUAL, word, null);
            let mut raw = Vec::new();
            for k in 0..corners {
                let sh = c.uc(PRIM_INDEX_STRIDE * k);
                let field = c.uop(op::SHIFT_RIGHT_LOGICAL, word, sh);
                let index = c.uop(op::BITWISE_AND, field, mask);
                let past = c.icmp(op::U_GREATER_THAN_EQUAL, index, limit);
                culled = c.o(op::LOGICAL_OR, bool_ty, &[culled, past]);
                raw.push(index);
            }
            if let Some(&(_, top)) = c.io.frame_corners.iter().find(|(h, _)| *h == half) {
                let highest = raw[1..].iter().fold(raw[0], |m, &i| c.g(glsl::U_MAX, u, &[m, i]));
                c.f.raw(op::STORE, &[top, highest]);
            }
            let kept: Vec<u32> = raw.into_iter().map(|i| c.sel(u, culled, zero, i)).collect();
            let corners = c.o(op::COMPOSITE_CONSTRUCT, corner_ty, &kept);
            let pv = c.s.ptr(storage::OUTPUT, corner_ty);
            let at_v = c.o(op::ACCESS_CHAIN, pv, &[indices, slot]);
            c.out_store(at_v, corners);
            let pb = c.s.ptr(storage::OUTPUT, bool_ty);
            let at_c = c.o(op::ACCESS_CHAIN, pb, &[cull, slot]);
            c.out_store(at_c, culled);
            Ok(())
        })
    }

    /// `GS_ALLOC_REQ`: counts clamped to the entry's declared maxima; a multi-wave group publishes the primitive count.
    pub(super) fn mesh_outputs(
        &mut self,
        at: usize,
        alloc: ValueId,
        mesh: Option<(u32, u32, u8)>,
        vertices: ValueId,
        primitives: ValueId,
    ) -> R<()> {
        let (max_v, max_p, _) =
            mesh.ok_or_else(|| no("mesh output maxima not carried by the module"))?;
        if std::mem::replace(&mut self.io.mesh_alloc, true) {
            return Err(refuse_at(at, "second mesh output allocation"));
        }
        let u = self.s.u32();
        let mp = self.uc(max_p);
        let p = self.val(primitives);
        let p = self.g(glsl::U_MIN, u, &[p, mp]);
        if multi_wave_mesh(self.m) {
            let counts = self.io.frame_counts.ok_or_else(|| refuse_at(at, "multi-wave mesh allocation without its entry frame"))?;
            let v = self.val(vertices);
            let mv = self.uc(max_v);
            let v = self.g(glsl::U_MIN, u, &[v, mv]);
            let (scope, relaxed) = (self.uc(SCOPE_WORKGROUP), self.uc(0));
            match counts {
                FrameCounts::Shared(counts) => {
                    for (count, n) in counts.into_iter().zip([v, p]) {
                        self.f.raw(OP_ATOMIC_STORE, &[count, scope, relaxed, n]);
                    }
                }
                FrameCounts::Own(counts) => {
                    for (count, n) in counts.into_iter().zip([v, p]) {
                        self.f.raw(op::STORE, &[count, n]);
                    }
                }
            }
            return Ok(());
        }
        if !self.value_block(alloc).is_some_and(|b| block_runs_once(self.m, b)) {
            return Err(refuse_at(at, "mesh output allocation that may run more than once"));
        }
        let v = self.val(vertices);
        let mv = self.uc(max_v);
        let v = self.g(glsl::U_MIN, u, &[v, mv]);
        // Zero allocated vertices cannot be indexed even by a culled primitive (VUID-07118/12333); clamp primitives to 0 when v == 0.
        let zero = self.uc(0);
        let no_verts = self.icmp(op::I_EQUAL, v, zero);
        let p = self.sel(u, no_verts, zero, p);
        self.io.mesh_counts = true;
        self.f.raw(OP_SET_MESH_OUTPUTS_EXT, &[v, p]);
        let counts = [v, p].map(|n| {
            let var = self.zeroed_u32();
            self.f.raw(op::STORE, &[var, n]);
            var
        });
        self.io.mesh_allocated = Some(counts);
        Ok(())
    }
}
