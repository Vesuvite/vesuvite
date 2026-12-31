use super::super::types::{
    BARRIER_SEMANTICS, DEVICE_BARRIER_SEMANTICS, SCOPE_DEVICE, SCOPE_WORKGROUP, TypeKey, builtin, cap, dec, op, storage,
};
use super::super::{Ctx, OwnRounding, R, refuse_at};
use super::varyings::{Carrier, Decl, varying_decl};
use super::{
    BUILTIN_CLIP_DISTANCE, BUILTIN_CULL_DISTANCE, CAP_CLIP_DISTANCE, CAP_CULL_DISTANCE,
    DEC_COMPONENT, DEC_INDEX, DEC_PER_PRIMITIVE_EXT, GLSL_UNPACK_HALF_2X16, MeshOut, OutKey,
};
use crate::HwStage;
use crate::v2::contracts::WaveModel;
use crate::v2::host::SliceOwner;
use crate::v2::ir::{ExportFormat, ExportTarget, IoOp, Op, ValueId, Varying};
use crate::v2::lift_io::distance_plan;
use crate::v2::schedule::{EffectBinding, EffectKind, Reach, Step, data_export, multi_wave_mesh, predicate_parts};

impl Ctx<'_> {
    pub(super) fn output_var(&mut self, key: OutKey, ty: u32) -> u32 {
        if let Some(&v) = self.io.outputs.get(&key) {
            return v;
        }
        let v = self.s.global(storage::OUTPUT, ty);
        match key {
            OutKey::Location(l, c) => {
                self.s.decorate(v, dec::LOCATION, &[l]);
                if c != 0 {
                    self.s.decorate(v, DEC_COMPONENT, &[u32::from(c)]);
                }
            }
            OutKey::Builtin(b) => {
                self.s.decorate(v, dec::BUILT_IN, &[b]);
                // `NoContraction` leaves the bits of a division, a root, a logarithm or an exponential to the host.
                if matches!(b, builtin::POSITION | BUILTIN_CLIP_DISTANCE | BUILTIN_CULL_DISTANCE) && !matches!(self.own_rounding, OwnRounding::Free) {
                    self.s.decorate(v, dec::INVARIANT, &[]);
                }
            }
            OutKey::Dual(i) => {
                self.s.decorate(v, dec::LOCATION, &[0]);
                self.s.decorate(v, DEC_INDEX, &[i]);
            }
        }
        self.io.outputs.insert(key, v);
        v
    }

    /// Render target `n`'s output: `Location n`, or `Location 0, Index n` of a dual-source pair; `None` drops it.
    fn target_out(&self, n: u8) -> Option<(OutKey, Carrier)> {
        let l = u32::from(n);
        let comp = self.m.interface.outputs.iter().find(|s| s.location == l && !s.per_primitive).and_then(|s| s.comp);
        let key = match (self.plan.options().dual_src_blend, l) {
            (true, 0 | 1) => OutKey::Dual(l),
            (true, _) => return None,
            (false, _) => OutKey::Location(l, 0),
        };
        Some((key, Carrier::target(comp)))
    }

    fn store_component(&mut self, var: u32, elem: u32, comp: u32, value: u32) {
        let p = self.s.ptr(storage::OUTPUT, elem);
        let k = self.s.uc(comp);
        let at = self.o(op::ACCESS_CHAIN, p, &[var, k]);
        self.f.raw(op::STORE, &[at, value]);
    }

    /// One export: each enabled channel stores the dword (or, compressed, its half) it carries.
    #[allow(clippy::too_many_arguments)]
    fn export(
        &mut self,
        at: usize,
        target: ExportTarget,
        format: ExportFormat,
        data: &[ValueId],
        channels: u8,
        slot: Option<ValueId>,
        half: u8,
    ) -> R<()> {
        let stage = self.m.stage;
        let (key, carrier) = match (stage, target) {
            (HwStage::Ps, ExportTarget::Mrt(n)) => match self.target_out(n) {
                Some(out) => out,
                None => return Ok(()),
            },
            (HwStage::Ps, ExportTarget::Null) => return Ok(()),
            (HwStage::Ps, ExportTarget::Z) => {
                return self.export_z(at, format, data, channels);
            }
            (HwStage::Vs, ExportTarget::Pos(0)) => (OutKey::Builtin(builtin::POSITION), Carrier::F32),
            (HwStage::Ms, ExportTarget::Pos(0)) => {
                return self.mesh_position(at, format, data, channels, slot);
            }
            (HwStage::Vs | HwStage::Ms, ExportTarget::Pos(k)) => {
                return self.export_distances(at, k, format, data, channels, slot);
            }
            (HwStage::Vs, ExportTarget::Param(n)) => {
                return self.vs_param(at, n, format, data, channels);
            }
            (HwStage::Ms, ExportTarget::Prim) => {
                return self.mesh_primitive(at, format, data, channels, slot, half);
            }
            (HwStage::Ms, ExportTarget::Param(n)) => {
                return self.mesh_param(at, n, format, data, channels, slot);
            }
            _ => return Err(refuse_at(at, "export target outside its stage")),
        };
        let elem = self.carrier_ty(carrier);
        let v4 = self.s.vec(elem, 4);
        let var = self.output_var(key, v4);
        let enabled: Vec<u32> = (0..4).filter(|k| channels >> k & 1 != 0).collect();
        if enabled.len() != data.len() {
            return Err(refuse_at(at, "export channels disagree with the data"));
        }
        let mut values = Vec::with_capacity(enabled.len());
        for (&k, &d) in enabled.iter().zip(data) {
            values.push(self.export_channel(at, format, carrier, k, d)?);
        }
        // A whole-vector export is one store; a partial one leaves the other channels as they were.
        if enabled.len() == 4 {
            let whole = self.o(op::COMPOSITE_CONSTRUCT, v4, &values);
            self.f.raw(op::STORE, &[var, whole]);
        } else {
            for (&k, value) in enabled.iter().zip(values) {
                self.store_component(var, elem, k, value);
            }
        }
        Ok(())
    }

    /// The enabled channels of a varying export that some signature element carries: `(variable, decl, channel, data)`.
    pub(super) fn varying_stores(
        &mut self,
        at: usize,
        location: u32,
        per_primitive: bool,
        array: Option<u32>,
        data: &[ValueId],
        channels: u8,
    ) -> R<Vec<(u32, Decl, u8, ValueId)>> {
        let enabled: Vec<u8> = (0..4).filter(|k| channels >> k & 1 != 0).collect();
        if enabled.len() != data.len() {
            return Err(refuse_at(at, "export channels disagree with the data"));
        }
        let slots = if per_primitive { &self.m.interface.primitive_outputs } else { &self.m.interface.outputs };
        let mut out = Vec::new();
        for (&k, &value) in enabled.iter().zip(data) {
            let Some(d) = varying_decl(slots, location, per_primitive, k).map_err(|why| refuse_at(at, why))? else {
                continue;
            };
            let key = OutKey::Location(d.location, d.component);
            let fresh = !self.io.outputs.contains_key(&key);
            let mut ty = self.decl_ty(d);
            if let Some(len) = array {
                let n = self.s.uc(len);
                ty = self.s.ty(TypeKey::Array(ty, n, None));
            }
            let var = self.output_var(key, ty);
            if fresh && per_primitive {
                self.s.decorate(var, DEC_PER_PRIMITIVE_EXT, &[]);
            }
            out.push((var, d, k, value));
        }
        Ok(out)
    }

    /// The pointer to channel `k` of varying `d` in `var`, element `slot` of a mesh array.
    pub(super) fn varying_ptr(&mut self, var: u32, d: Decl, slot: Option<u32>, k: u8) -> u32 {
        let mut path = vec![var];
        path.extend(slot);
        if d.comps > 1 {
            let c = self.s.uc(u32::from(k - d.component));
            path.push(c);
        }
        if path.len() == 1 {
            return var;
        }
        let elem = self.carrier_ty(d.carrier);
        let p = self.s.ptr(storage::OUTPUT, elem);
        self.o(op::ACCESS_CHAIN, p, &path)
    }

    /// `exp param<n>` of a vertex entry: each carried channel into its signature element's variable.
    fn vs_param(
        &mut self,
        at: usize,
        n: u8,
        format: ExportFormat,
        data: &[ValueId],
        channels: u8,
    ) -> R<()> {
        let Some(Varying { location, .. }) = self.param_location(at, n)? else {
            return Ok(());
        };
        for (var, d, k, value) in self.varying_stores(at, location, false, None, data, channels)? {
            let x = self.export_channel(at, format, d.carrier, u32::from(k), value)?;
            let ptr = self.varying_ptr(var, d, None, k);
            self.f.raw(op::STORE, &[ptr, x]);
        }
        Ok(())
    }

    /// `exp pos<k>` (k ≥ 1): the k-th distance row's clip and cull channels; a mesh lane writes its vertex's arrays.
    fn export_distances(
        &mut self,
        at: usize,
        k: u8,
        format: ExportFormat,
        data: &[ValueId],
        channels: u8,
        slot: Option<ValueId>,
    ) -> R<()> {
        let plan = distance_plan(&self.m.interface.outputs).map_err(|why| refuse_at(at, why))?;
        if !matches!(format, ExportFormat::Full32) {
            return Err(refuse_at(at, "distance export format"));
        }
        let enabled: Vec<u8> = (0..4).filter(|c| channels >> c & 1 != 0).collect();
        if enabled.len() != data.len() {
            return Err(refuse_at(at, "export channels disagree with the data"));
        }
        // `exp pos1` with no clip/cull or misc SV_* outputs in OSG1 is a hardware-ignored terminating position export.
        if self.m.stage == HwStage::Vs && k == 1 && plan.rows.is_empty() {
            return Ok(());
        }
        let row = *plan
            .rows
            .get(usize::from(k) - 1)
            .ok_or_else(|| refuse_at(at, "position export without a distance row"))?;
        let mut stores = Vec::new();
        for (b, elems) in [(BUILTIN_CLIP_DISTANCE, &plan.clip), (BUILTIN_CULL_DISTANCE, &plan.cull)] {
            for (index, &(r, col)) in elems.iter().enumerate() {
                if r != row {
                    continue;
                }
                let n = enabled
                    .iter()
                    .position(|&c| c == col)
                    .ok_or_else(|| refuse_at(at, "distance channel the export leaves out"))?;
                stores.push((n, b, elems.len() as u32, index as u32, col));
            }
        }
        // Data order: a paired mesh export binds store `n` to data `n`.
        stores.sort_unstable();
        let f = self.s.f32();
        let array = |c: &mut Self, b: u32, len: u32| {
            c.s.cap(if b == BUILTIN_CLIP_DISTANCE { CAP_CLIP_DISTANCE } else { CAP_CULL_DISTANCE });
            let len = c.s.uc(len);
            c.s.ty(TypeKey::Array(f, len, None))
        };
        if self.m.stage != HwStage::Ms {
            for (n, b, len, index, col) in stores {
                let value = self.export_channel(at, format, Carrier::F32, u32::from(col), data[n])?;
                let arr = array(self, b, len);
                let var = self.output_var(OutKey::Builtin(b), arr);
                self.store_component(var, f, index, value);
            }
            return Ok(());
        }
        let prechecked = slot.is_some();
        let (slot, max_v, ..) = self.mesh_slot(slot, at)?;
        let mut vars = Vec::with_capacity(stores.len());
        for &(_, b, len, ..) in &stores {
            let arr = array(self, b, len);
            vars.push(self.mesh_array(b, arr, max_v));
        }
        self.allocated(at, slot, MeshOut::Vertex, prechecked, |c| {
            let p = c.s.ptr(storage::OUTPUT, f);
            for ((n, _, _, index, col), var) in stores.into_iter().zip(vars) {
                let value = c.export_channel(at, format, Carrier::F32, u32::from(col), data[n])?;
                let i = c.s.uc(index);
                let ptr = c.o(op::ACCESS_CHAIN, p, &[var, slot, i]);
                c.out_store(ptr, value);
            }
            Ok(())
        })
    }

    /// One export channel as a value of the output's carrier; compressed integer halves zero- or sign-extend.
    pub(super) fn export_channel(
        &mut self,
        at: usize,
        format: ExportFormat,
        carrier: Carrier,
        k: u32,
        d: ValueId,
    ) -> R<u32> {
        let elem = self.carrier_ty(carrier);
        let src_ty = self.value(d).ty;
        let src = self.val(d);
        if matches!(format, ExportFormat::Full32 | ExportFormat::Full32Abgr)
            && carrier == Carrier::F32
            && src_ty == crate::v2::ir::Ty::F32
        {
            return Ok(src);
        }
        let word = self
            .bits32(src, src_ty)
            .map_err(|_| refuse_at(at, "export data width"))?;
        Ok(match (format, carrier) {
            (ExportFormat::Full32 | ExportFormat::Full32Abgr, Carrier::U32) => word,
            (ExportFormat::Full32 | ExportFormat::Full32Abgr, _) => self.bitcast(elem, word),
            (ExportFormat::Compressed16, Carrier::F32) => {
                let f2 = self.s.vec(elem, 2);
                let pair = self.g(GLSL_UNPACK_HALF_2X16, f2, &[word]);
                self.o(op::COMPOSITE_EXTRACT, elem, &[pair, k & 1])
            }
            (ExportFormat::Compressed16, Carrier::U32) => {
                let (sh, mask) = (self.uc(16 * (k & 1)), self.uc(0xffff));
                let x = self.uop(op::SHIFT_RIGHT_LOGICAL, word, sh);
                self.uop(op::BITWISE_AND, x, mask)
            }
            (ExportFormat::Compressed16, Carrier::I32) => {
                let (up, down) = (self.uc(16 - 16 * (k & 1)), self.uc(16));
                let x = self.uop(op::SHIFT_LEFT_LOGICAL, word, up);
                let x = self.bitcast(elem, x);
                self.o(op::SHIFT_RIGHT_ARITHMETIC, elem, &[x, down])
            }
        })
    }

    /// `exp mrtz`: depth in x and the sample mask in z; stencil and alpha refuse.
    fn export_z(
        &mut self,
        at: usize,
        format: ExportFormat,
        data: &[ValueId],
        channels: u8,
    ) -> R<()> {
        if format != ExportFormat::Full32 || channels & !0b101 != 0 {
            return Err(refuse_at(
                at,
                "depth export other than depth and sample mask",
            ));
        }
        let mut data = data.iter();
        if channels & 1 != 0 {
            let d = *data
                .next()
                .ok_or_else(|| refuse_at(at, "depth export data"))?;
            let (src, ty) = (self.val(d), self.value(d).ty);
            let word = self.bits32(src, ty)?;
            let f = self.s.f32();
            let depth = self.bitcast(f, word);
            let var = self.output_var(OutKey::Builtin(builtin::FRAG_DEPTH), f);
            self.f.raw(op::STORE, &[var, depth]);
            self.io.frag_depth = true;
        }
        if channels & 4 != 0 {
            let d = *data
                .next()
                .ok_or_else(|| refuse_at(at, "sample mask export data"))?;
            let (src, ty) = (self.val(d), self.value(d).ty);
            let word = self.bits32(src, ty)?;
            let u = self.s.u32();
            let one = self.s.uc(1);
            let arr = self.s.ty(TypeKey::Array(u, one, None));
            let var = self.output_var(OutKey::Builtin(builtin::SAMPLE_MASK), arr);
            self.store_component(var, u, 0, word);
        }
        Ok(())
    }

    /// Demote the predicated lanes, or those of them where `condition` holds.
    pub(super) fn kill(&mut self, condition: Option<ValueId>) {
        self.s.cap(cap::DEMOTE_TO_HELPER_INVOCATION);
        let Some(c) = condition else {
            self.f.raw(op::DEMOTE_TO_HELPER_INVOCATION, &[]);
            return;
        };
        let cond = self.val(c);
        let (body, merge) = (self.s.id(), self.s.id());
        self.f.raw(op::SELECTION_MERGE, &[merge, 0]);
        self.f.raw(op::BRANCH_CONDITIONAL, &[cond, body, merge]);
        self.f.label(body);
        self.f.raw(op::DEMOTE_TO_HELPER_INVOCATION, &[]);
        self.f.raw(op::BRANCH, &[merge]);
        self.f.label(merge);
    }

    /// A `Function` `u32` initialized to 0 in the entry block, so every load is dominated.
    pub(super) fn zeroed_u32(&mut self) -> u32 {
        let u = self.s.u32();
        let ptr = self.s.ptr(storage::FUNCTION, u);
        let (id, zero) = (self.s.id(), self.s.uc(0));
        super::super::types::inst(&mut self.vars, op::VARIABLE, &[ptr, id, storage::FUNCTION, zero]);
        id
    }

    /// Emit one interface effect under its lane predicate.
    pub(in crate::v2::emit_spirv) fn io_effect(&mut self, step: Step) -> R<()> {
        let v = step.value;
        let value = self.value(v);
        let at = value.offset;
        let Op::Io(io) = &value.op else {
            return Err(refuse_at(at, "interface effect"));
        };
        if !data_export(&io.op) && matches!(io.op, IoOp::Export { .. }) {
            return Ok(());
        }
        match &io.op {
            IoOp::Barrier { .. } => {
                if !matches!(self.m.stage, HwStage::Cs | HwStage::Ms) {
                    return Err(refuse_at(at, "workgroup barrier outside a compute entry"));
                }
                if !self.plan.execution().barriers.0.contains(&v) {
                    return Err(refuse_at(at, "barrier outside the certified trace"));
                }
                let (memory, semantics) = match self.plan.schedule().device_order.reach(v) {
                    Reach::Shared => (SCOPE_WORKGROUP, BARRIER_SEMANTICS),
                    Reach::Group => (SCOPE_WORKGROUP, DEVICE_BARRIER_SEMANTICS),
                    Reach::Device => (SCOPE_DEVICE, DEVICE_BARRIER_SEMANTICS),
                };
                let execution = self.uc(SCOPE_WORKGROUP);
                let (memory, sem) = (self.uc(memory), self.uc(semantics));
                self.guarded(&step, |c| {
                    c.f.raw(op::CONTROL_BARRIER, &[execution, memory, sem]);
                    Ok(None)
                })?;
            }
            IoOp::GsAllocReq {
                vertices,
                primitives,
            } => {
                let (vertices, primitives) = (*vertices, *primitives);
                let mesh = self.io.mesh;
                let guards = self.layout.guards.len();
                self.guarded(&step, |c| {
                    c.mesh_outputs(at, v, mesh, vertices, primitives)?;
                    Ok(None)
                })?;
                if self.layout.guards.len() != guards {
                    let wave_rendezvous = multi_wave_mesh(self.m)
                        && io.guard.is_some()
                        && self.value(v).guard.is_none()
                        && (self.plan.host().lowering_meta.predicates_lowered
                            || predicate_parts(self.m, v).0.is_empty());
                    if !wave_rendezvous {
                        return Err(refuse_at(at, "mesh output allocation under a lane predicate"));
                    }
                }
            }
            IoOp::Kill { condition } => {
                if self.m.stage != HwStage::Ps {
                    return Err(refuse_at(at, "kill outside a pixel entry"));
                }
                let condition = *condition;
                self.guarded(&step, |c| {
                    c.kill(condition);
                    Ok(None)
                })?;
            }
            IoOp::Demote => {
                if self.m.stage != HwStage::Ps {
                    return Err(refuse_at(at, "demote outside a pixel entry"));
                }
                self.guarded(&step, |c| {
                    c.kill(None);
                    Ok(None)
                })?;
            }
            IoOp::Export {
                target,
                format,
                data,
                channels,
                slot,
                ..
            } => {
                let (target, format, channels, slot) = (*target, *format, *channels, *slot);
                let data = data.clone();
                let half = match self.plan.host().origin_of(v).map(|o| o.owner) {
                    Some(SliceOwner::Slice(h)) => h,
                    _ => 0,
                };
                let paired_export = self.plan.host().model == WaveModel::LanePairs
                    && matches!(self.plan.host().origin_of(v).map(|o| o.owner), Some(SliceOwner::Slice(_)));
                let guards = self.layout.guards.len();
                self.io.export_words.clear();
                if slot.is_some() {
                    self.export(at, target, format, &data, channels, slot, half)?;
                } else {
                    self.guarded(&step, |c| {
                        c.export(at, target, format, &data, channels, None, half)?;
                        Ok(None)
                    })?;
                }
                if paired_export {
                    let predicate = match self.layout.guards[guards..].last() {
                        Some(g) if g.step == step => g.predicate,
                        Some(_) => return Err(refuse_at(at, "paired export guard")),
                        None => 0,
                    };
                    let words = std::mem::take(&mut self.io.export_words);
                    if words.is_empty() {
                        return Err(refuse_at(at, "paired export without a store"));
                    }
                    self.bindings.push(EffectBinding { step, predicate, kind: EffectKind::Export, words });
                }
            }
            IoOp::VertexFetch { row, comps } => {
                let (row, comps) = (*row, *comps);
                let result = io
                    .op
                    .result()
                    .ok_or_else(|| refuse_at(at, "vertex fetch result"))?;
                let id = self
                    .guarded(&step, |c| c.vertex_fetch(at, row, comps, result).map(Some))?
                    .ok_or_else(|| refuse_at(at, "vertex fetch result"))?;
                self.set_result(v, id);
            }
        }
        Ok(())
    }
}
