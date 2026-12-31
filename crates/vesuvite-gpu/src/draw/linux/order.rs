//! What a draw or dispatch may read and write, from its shaders' own resource use and what is bound, for `crate::frameorder`.

use std::collections::BTreeSet;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

use vesuvite_shader::ResourceType;

use super::*;
use crate::frameorder::{self, Images, Op, Place, Program, ProgramStage, Reach, Touch, Unknown, Via};
use crate::pipeline::host::Stage;

/// What a pipeline's fixed state writes.
#[derive(Clone, Default)]
struct Writes {
    program: Arc<Program>,
    /// Per target: written, and read by its blending.
    targets: Vec<(bool, bool)>,
    /// Depth read, depth or stencil written.
    depth: (bool, bool),
}

static WRITES: Mutex<Option<crate::host::FastMap<u64, Arc<Writes>>>> = Mutex::new(None);

fn writes_of(p: &HostPipeline) -> Arc<Writes> {
    let mut known = WRITES.lock().unwrap_or_else(|e| e.into_inner());
    Arc::clone(known.get_or_insert_with(Default::default).entry(p.id.raw()).or_insert_with(|| Arc::new(make_writes(p))))
}

fn make_writes(p: &HostPipeline) -> Writes {
    let stage = |s: &Stage| ProgramStage { stage: s.shader.stage, hash: s.shader.hash.clone(), name: s.shader.title_name().map(str::to_owned) };
    let program = Arc::new(Program { id: p.id.raw(), name: p.name.clone(), stages: p.stages.iter().map(stage).collect() });
    let Some(graphics) = p.graphics.as_deref() else {
        // No state to tell from: everything bound is written.
        return Writes { program, targets: vec![(true, true); 8], depth: (true, true) };
    };
    let blend = &graphics.blend;
    let targets = (0..8)
        .map(|i| {
            let t = &blend.render_target[if blend.independent_blend_enable != 0 { i } else { 0 }];
            let part = t.render_target_write_mask & 0xf != 0xf;
            (t.render_target_write_mask != 0, t.blend_enable != 0 || t.logic_op_enable != 0 || part)
        })
        .collect();
    let d = graphics.depth_stencil();
    let depth_write = d.depth_enable != 0 && d.depth_write_mask != 0;
    let stencil_write = d.stencil_enable != 0 && d.stencil_write_mask != 0;
    Writes { program, targets, depth: (d.depth_enable != 0 || d.stencil_enable != 0, depth_write || stencil_write) }
}

fn buffer(at: u64, len: u64, via: Via) -> Touch {
    Touch::new(Place::Buffer { at, len }, via, true, false)
}

#[derive(Default)]
struct Found {
    touches: Vec<Touch>,
    unknown: Vec<Unknown>,
}

impl Found {
    fn view(&mut self, view: &crate::descriptor::View, stores: (bool, bool)) {
        frameorder::push_view(view, stores, &mut self.touches, &mut self.unknown);
    }

    /// Whether images of these places are read too, whole as they are; `None` where a place or a read is not known.
    fn reads_any_of(&self, places: impl Iterator<Item = Option<Place>>) -> Option<bool> {
        let memory = |place: &Place| if let Place::Image { at, len, .. } = *place { Some((at, at + len)) } else { None };
        let read: Vec<_> = self.touches.iter().filter_map(|touch| memory(&touch.place)).collect();
        let mut known = !self.unknown.iter().any(|unknown| unknown.reads_images);
        for place in places {
            match place.as_ref().and_then(memory) {
                Some((start, end)) if read.iter().any(|&(from, to)| from < end && start < to) => return Some(true),
                Some(_) => {}
                None => known = false,
            }
        }
        known.then_some(false)
    }

    fn unknown(&mut self, unknown: Unknown) {
        if !unknown.touches_nothing() || unknown.why == Reach::Structures {
            self.unknown.push(unknown);
        }
    }

    /// One entry a resource and use, reads and writes joined.
    fn settle(mut self) -> (Vec<Touch>, Vec<Unknown>) {
        let mut seen: crate::host::FastMap<(Place, Via), usize> = Default::default();
        let mut touches: Vec<Touch> = Vec::with_capacity(self.touches.len());
        for t in self.touches {
            match seen.entry((t.place.clone(), t.via)) {
                std::collections::hash_map::Entry::Occupied(at) => {
                    let known = &mut touches[*at.get()];
                    known.reads |= t.reads;
                    known.writes |= t.writes;
                }
                std::collections::hash_map::Entry::Vacant(at) => {
                    at.insert(touches.len());
                    touches.push(t);
                }
            }
        }
        self.unknown.sort_unstable_by_key(|u| (u.why.name(), u.at, u.writes_buffers, u.writes_images));
        self.unknown.dedup();
        (touches, self.unknown)
    }
}

impl State {
    /// Notes the draw or dispatch about to be recorded with `p` (`crate::frameorder`).
    #[inline(always)]
    pub(super) fn order(&self, list: &HostList, p: &HostPipeline, kind: &'static str, args: &[u32]) {
        frameorder::op(list, || self.order_op(p, kind, args, None));
    }

    /// [`Self::order`] of an indirect one: its records at `arguments`, `bytes` long, and where its count lies.
    #[inline(always)]
    pub(super) fn order_indirect(&self, list: &HostList, p: &HostPipeline, args: &[u32], arguments: (u64, u64), count: Option<u64>) {
        frameorder::op(list, || self.order_op(p, if p.compute { "dispatch" } else { "draw" }, args, Some((arguments, count))));
    }

    #[cold]
    fn order_op(&self, p: &HostPipeline, kind: &'static str, args: &[u32], indirect: Option<((u64, u64), Option<u64>)>) -> Op {
        let writes = writes_of(p);
        let mut found = Found::default();
        for stage in &p.stages {
            self.order_stage(stage, p.compute, &mut found);
        }
        if !p.compute {
            self.order_fixed(p, &writes, &mut found);
        }
        if let Some(((at, len), count)) = indirect {
            found.touches.push(buffer(at, len, Via::Arguments));
            found.touches.extend(count.map(|at| buffer(at, 4, Via::Count)));
        }
        let (touches, unknown) = found.settle();
        Op {
            kind,
            program: Some(Arc::clone(&writes.program)),
            args: args.to_vec(),
            indirect: indirect.is_some(),
            touches,
            unknown,
            constants: self.order_constants(p),
        }
    }

    /// Whether a shader of a draw with `p` is given a view of the memory of a color target or the depth picture bound now; `None` where that is not known.
    pub(super) fn reads_its_targets(&self, p: &HostPipeline) -> Option<bool> {
        let mut found = Found::default();
        p.stages.iter().for_each(|stage| self.order_stage(stage, false, &mut found));
        let targets = self.targets.iter().chain([&self.depth]).filter_map(crate::descriptor::TargetRef::view);
        found.reads_any_of(targets.map(|target| frameorder::image_place(target.resource, Images::WHOLE)))
    }

    /// Hash of the root constants the shaders are given and, for a draw, of its viewports and other dynamic state.
    fn order_constants(&self, p: &HostPipeline) -> u64 {
        let mut hash = std::hash::DefaultHasher::new();
        // Its shaders are given every root constant.
        let constants = self.roots_ref(p.compute).iter().enumerate();
        constants.for_each(|(slot, root)| if let Root::Constants(words) = root { (slot, words).hash(&mut hash) });
        if !p.compute {
            for v in &self.viewports {
                [v.top_left_x, v.top_left_y, v.width, v.height, v.min_depth, v.max_depth].map(f32::to_bits).hash(&mut hash);
            }
            for r in &self.scissors {
                [r.left, r.top, r.right, r.bottom].hash(&mut hash);
            }
            (self.topology, self.quad_mask, self.stencil_ref).hash(&mut hash);
            self.blend_factor.map(|b| b.map(f32::to_bits)).hash(&mut hash);
            self.depth_bounds.map(|(a, b)| (a.to_bits(), b.to_bits())).hash(&mut hash);
        }
        hash.finish()
    }

    /// Targets, depth, vertex and index buffers.
    fn order_fixed(&self, p: &HostPipeline, writes: &Writes, found: &mut Found) {
        for (i, target) in self.targets.iter().enumerate() {
            let Some(record) = target.view() else { continue };
            let (written, read) = writes.targets.get(i).copied().unwrap_or((true, true));
            let part = record.desc().map_or(Images::WHOLE, |d| Images {
                mips: (d.mip_slice, 1),
                slices: (d.first_array_slice, d.array_size),
                planes: (d.plane_slice, 1),
            });
            if written && let Some(place) = frameorder::image_place(record.resource, part) {
                found.touches.push(Touch::new(place, Via::Target, read, true));
            }
        }
        if let Some(record) = self.depth.view().filter(|_| writes.depth.0) {
            let planes = record.depth_desc().map_or((0, u32::MAX), |d| frameorder::depth_planes(d.format.0));
            let part = record.depth_desc().map_or(Images::WHOLE, |d| Images { mips: (d.mip_slice, 1), slices: (d.first_array_slice, d.array_size), planes });
            if let Some(place) = frameorder::image_place(record.resource, part) {
                found.touches.push(Touch::new(place, Via::Depth, true, writes.depth.1));
            }
        }
        if p.mesh {
            return;
        }
        let used = |slot: usize| slot < 32 && p.slots & (1 << slot) != 0;
        let vertices = self.vertex_buffers.iter().enumerate().filter(|&(i, _)| used(i)).filter_map(|(_, v)| v.as_ref());
        found.touches.extend(vertices.filter(|v| v.address != 0 && v.size != 0).map(|v| buffer(v.address, u64::from(v.size), Via::Vertices)));
        found.touches.extend(self.index_buffer.iter().filter(|i| i.address != 0 && i.size != 0).map(|i| buffer(i.address, u64::from(i.size), Via::Indices)));
    }

    fn order_stage(&self, stage: &Stage, compute: bool, found: &mut Found) {
        let t = stage.translated();
        let stores = (t.stores, t.stores_images);
        let access = dynamic_heap_access(&t.used);
        if let Some(heap) = self.view_heap() {
            for table in &stage.plan.tables {
                self.order_table(heap, table, access.as_ref(), compute, stores, found);
            }
            let named = t.used.iter().filter(|u| u.root == RootType::ResourceHeap && u.kind != ResourceType::Sampler);
            for slot in named.map(|u| u.table_offset_dwords / 8).collect::<BTreeSet<_>>() {
                if let Some(view) = heap.handle(slot).and_then(|h| crate::descriptor::view_with_key(h, false).1) {
                    found.view(&view, stores);
                }
            }
            // A shader without the title's record of its heap use may use all of it, if it is given the heap at all.
            let given = stage.spv.user_data.iter().any(|u| u.root == RootType::ResourceHeap) || t.used.iter().any(|u| u.root == RootType::ResourceHeap);
            let (reads_buffers, reads_images, writes_buffers, writes_images) = match access {
                Some(a) if a.known => (a.read_buffer || a.uav_any, a.read_image || a.uav_image, a.uav_any && stores.0, a.uav_image && stores.1),
                Some(_) => (true, true, stores.0, stores.1),
                None => (given, given, given && stores.0, given && stores.1),
            };
            found.unknown(Unknown { why: Reach::Heap, at: heap.start, reads_buffers, reads_images, writes_buffers, writes_images });
        }
        if stage.plan.memory || DeclaredGlobals::of_stage(&t.host).needs_memory() {
            let writes = t.stores && t.stores_by_address;
            found.unknown(Unknown { why: Reach::Address, at: 0, reads_buffers: true, reads_images: false, writes_buffers: writes, writes_images: false });
        }
        if stage.heap_structures {
            found.unknown(Unknown::structures(self.view_heap().map_or(0, |h| h.start)));
        }
        for (slot, dword) in stage.plan.structure_user.iter().flatten() {
            match self.structure_view_address(compute, *slot, *dword) {
                Some(at) if at != 0 => found.touches.push(Touch::new(Place::Structure { at }, Via::Structure, true, false)),
                Some(_) => {}
                None => found.unknown(Unknown::structures(0)),
            }
        }
        for b in &stage.spv.root_bindings {
            self.order_root(b.kind, b.slot, compute, stores.0, found);
        }
        // It is given addresses, and no binding says of which root views; the title's own list of what it reads does.
        for u in t.used.iter().filter(|u| u.root == RootType::Descriptor) {
            let kind = match u.kind {
                ResourceType::Cbv => RootDescKind::Cbv,
                ResourceType::Uav => RootDescKind::Uav,
                ResourceType::Srv | ResourceType::Sampler | ResourceType::Other(_) => RootDescKind::Srv,
            };
            self.order_root(kind, u.slot, compute, stores.0, found);
        }
    }

    /// The entries of a table the stage names, and all of them where it picks one by an index.
    fn order_table(
        &self,
        heap: &'static crate::descriptor::Heap,
        table: &crate::pipeline::host::TablePlan,
        access: Option<&vesuvite_gpu_abi::DynamicHeapAccess>,
        compute: bool,
        stores: (bool, bool),
        found: &mut Found,
    ) {
        let Some(&Root::Table(base)) = self.roots_ref(compute).get(usize::from(table.slot)) else { return };
        let Some(first) = heap.index(base) else { return };
        let mut slots: BTreeSet<u32> = table.used.iter().filter(|u| u.kind != ResourceType::Sampler).map(|u| u.table_offset_dwords / 8).collect();
        for idx in &table.indexed {
            let c = self.user_value(compute, idx.constant_slot, RootType::Constants, idx.constant_dword);
            slots.insert(idx.byte_offset.wrapping_add(c << idx.shift) / 32);
        }
        slots.extend(table.halves.iter().copied());
        for (w, &word) in table.slot_bits.iter().enumerate() {
            slots.extend((0..64).filter(|b| word >> b & 1 != 0).map(|b| w as u32 * 64 + b));
        }
        let picked = access.is_some_and(|a| a.known && (table.slot >= 64 || a.dynamic_table_mask & (1 << table.slot) != 0));
        if table.every_slot || picked {
            let described = self.table_described[usize::from(compute)]
                .get(usize::from(table.slot))
                .filter(|&&(at, ..)| at == base)
                .map_or(crate::tablefill::Described::None, |&(_, d, _)| d);
            let mut entries = Vec::new();
            if crate::tablefill::entries(described, &mut entries).is_some() {
                slots.extend(entries.iter().map(|e| e & crate::tablefill::INDEX));
            } else {
                found.unknown(Unknown {
                    why: Reach::Table,
                    at: base,
                    reads_buffers: true,
                    reads_images: true,
                    writes_buffers: stores.0,
                    writes_images: stores.1,
                });
            }
        }
        for k in slots {
            let handle = first.checked_add(k).and_then(|s| heap.handle(s));
            if let Some(view) = handle.and_then(|h| crate::descriptor::view_with_key(h, false).1) {
                found.view(&view, stores);
            }
        }
    }

    /// A root view: an address, whose length the title may not say.
    fn order_root(&self, kind: RootDescKind, slot: u8, compute: bool, stores: bool, found: &mut Found) {
        const MOST_CONSTANTS: u64 = 64 << 10;
        let Some(&Root::View(at, size)) = self.roots_ref(compute).get(usize::from(slot)) else { return };
        if at == 0 || crate::shadow::in_null_page(at) {
            return;
        }
        let (via, writes) = match kind {
            RootDescKind::Cbv => (Via::Constants, false),
            RootDescKind::Srv => (Via::Read, false),
            RootDescKind::Uav => (Via::Unordered, stores),
        };
        // Memory at its own address on the card, list memory among it, ends where its range does: later than the title's own block.
        let fixed = crate::fixed::answer(at).map(|shadow| shadow.span());
        let left = fixed.or_else(|| crate::shadow::extent(at)).map(|(start, len)| start + len - at);
        let len = match (size, left, kind) {
            (0, Some(left), RootDescKind::Cbv) => left.min(MOST_CONSTANTS),
            (0, Some(left), _) => left,
            (size, _, _) if size != 0 => size,
            _ => {
                found.unknown(Unknown { why: Reach::Lost, at, reads_buffers: true, reads_images: false, writes_buffers: writes, writes_images: false });
                return;
            }
        };
        let mut touch = Touch::new(Place::Buffer { at, len }, via, true, writes);
        touch.open = size == 0;
        found.touches.push(touch);
    }
}

#[cfg(test)]
#[path = "order_targets_tests.rs"]
mod targets_tests;
