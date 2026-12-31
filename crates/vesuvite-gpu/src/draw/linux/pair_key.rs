//! What a pair capture needs of a draw before it is bound: its passes, its mesh, its camera.

use vesuvite_perf_format::StageId;
use vesuvite_perf_format::pair::{GLOBAL_TABLE_ROOT, MAX_INSTANCE_BYTES};
use vesuvite_perf_format::v1::{RasterAreaSnapshot, ScissorSnapshot, ViewportSnapshot};

use super::*;
use crate::descriptor::View;
use crate::host::micro_capture::pairs::{self, DrawKey, DrawSeen};
use crate::pipeline::host::Stage;

/// Constant buffers are compared by their first bytes.
const MAX_VIEW_BYTES: u64 = 1024;
/// A root constant view has no size; the camera data is larger than this.
const ROOT_VIEW_BYTES: u64 = 256;

/// The content hash of title memory the CPU can read, or `None`.
fn content(address: u64, len: u64) -> Option<u64> {
    let mut bytes = [0u8; MAX_VIEW_BYTES as usize];
    let bytes = &mut bytes[..len.min(MAX_VIEW_BYTES) as usize];
    if bytes.is_empty() || !crate::host::read_into(address as *const u8, bytes) {
        return None;
    }
    let hash = blake3::hash(bytes);
    hash.as_bytes().first_chunk().map(|b| u64::from_le_bytes(*b))
}

fn stage_id(stage: &Stage) -> Option<StageId<'_>> {
    Some(StageId { hash: u64::from_str_radix(&stage.shader.hash, 16).ok()?, name: stage.shader.title_name() })
}

fn geometry_and_pixel(p: &HostPipeline) -> Option<(StageId<'_>, Option<StageId<'_>>)> {
    let geometry = p.stages.iter().find(|s| matches!(s.shader.stage, "mesh" | "vertex"))?;
    let pixel = p.stages.iter().find(|s| s.spv.is_pixel).and_then(stage_id);
    Some((stage_id(geometry)?, pixel))
}

impl State {
    /// Asks the list of pipelines to record whether to learn or save this dispatch of `groups` groups, 0 if only the card knows them, or repeats its answer.
    pub(super) fn ask_dispatch_capture(&self, list_id: u64, cmd: CmdListHandle, p: &HostPipeline, groups: u64) -> bool {
        pairs::active() && crate::host::micro_capture::claim_pair_draw(list_id, cmd, |frame| {
            let pipeline = p.id.raw();
            let class = pairs::classify(pipeline, || Some((stage_id(p.stages.first()?)?, None)), || records::picks(p)).filter(|c| c.listed.is_some())?;
            let key = DrawKey { size: groups, dispatch: true, ..DrawKey::default() };
            Some(DrawSeen { op: 0, listed: class.listed, frame, role: class.role, family: class.family, pipeline, needs_probe: class.needs_probe, key })
        })
    }

    /// Asks the pair capture whether to learn or save this draw, or repeats its answer; draws of other shaders cost one lookup.
    pub(super) fn wants_pair_capture(&self, list_id: u64, cmd: CmdListHandle, p: &HostPipeline) -> bool {
        if p.compute {
            return self.ask_dispatch_capture(list_id, cmd, p, 0);
        }
        crate::host::micro_capture::claim_pair_draw(list_id, cmd, |frame| {
            let pipeline = p.id.raw();
            let class = pairs::classify(pipeline, || geometry_and_pixel(p), || records::picks(p))?;
            // A pass without a depth target has no prepass, but may be listed.
            if self.depth_resource == 0 && class.listed.is_none() || pairs::passes(class.listed) {
                return None;
            }
            Some(DrawSeen { op: 0, listed: class.listed, frame, role: class.role, family: class.family, pipeline, needs_probe: class.needs_probe, key: self.pair_key(p, class.listed.is_none()) })
        })
    }

    /// `compare` reads the small and constant buffers, which only a pair is matched by.
    fn pair_key(&self, p: &HostPipeline, compare: bool) -> DrawKey {
        let content = |address, len| if compare { content(address, len) } else { None };
        let mut key = DrawKey { depth_target: self.depth_resource, ..DrawKey::default() };
        let mut views: Vec<(u64, u64)> = Vec::new();
        for stage in p.stages.iter().filter(|s| !s.spv.is_pixel) {
            self.table_buffers(stage, |address, len, constant| {
                if constant {
                    views.extend(content(address, len).map(|c| (len, c)));
                } else if len <= MAX_INSTANCE_BYTES {
                    key.instances.extend(content(address, len));
                } else {
                    key.meshes.push(address);
                    key.size = key.size.max(len);
                }
            });
            for b in &stage.spv.root_bindings {
                let Some(&Root::View(address, size)) = self.roots_ref(false).get(usize::from(b.slot)) else { continue };
                match b.kind {
                    _ if address == 0 => {}
                    RootDescKind::Cbv => {
                        let len = if size == 0 { ROOT_VIEW_BYTES } else { size };
                        views.extend(content(address, len).map(|c| (len, c)));
                    }
                    RootDescKind::Srv => key.meshes.push(address),
                    RootDescKind::Uav => {}
                }
            }
        }
        if !p.mesh {
            let used = |slot: usize| slot < 32 && p.slots & (1 << slot) != 0;
            key.meshes.extend(self.vertex_buffers.iter().enumerate().filter(|&(i, _)| used(i)).filter_map(|(_, v)| v.as_ref()).map(|v| v.address));
            key.meshes.extend(self.index_buffer.iter().map(|i| i.address));
        }
        // The largest first, the smaller content on a tie, so that both passes order them alike.
        views.sort_unstable_by_key(|&(len, c)| (std::cmp::Reverse(len), c));
        key.views = views.into_iter().map(|(_, c)| c).collect();
        for list in [&mut key.meshes, &mut key.instances] {
            list.sort_unstable();
            list.dedup();
        }
        key
    }

    /// Calls `found` with address, size and whether it is a constant buffer for each buffer the stage names in its own tables.
    fn table_buffers(&self, stage: &Stage, mut found: impl FnMut(u64, u64, bool)) {
        let Some(heap) = self.view_heap() else { return };
        for table in stage.plan.tables.iter().filter(|t| u32::from(t.slot) != GLOBAL_TABLE_ROOT) {
            let Some(&Root::Table(base)) = self.roots_ref(false).get(usize::from(table.slot)) else { continue };
            let Some(first) = heap.index(base) else { continue };
            let named = table.used.iter().map(|u| u.table_offset_dwords / 8);
            let bits = table.slot_bits.iter().enumerate().flat_map(|(w, &word)| (0..64).filter(move |b| word >> b & 1 != 0).map(move |b| w as u32 * 64 + b));
            let mut slots: Vec<u32> = named.chain(bits).collect();
            slots.sort_unstable();
            slots.dedup();
            for k in slots {
                let Some(view) = first.checked_add(k).and_then(|s| heap.handle(s)).and_then(|h| crate::descriptor::view_with_key(h, false).1) else {
                    continue;
                };
                match view {
                    View::Constant(address, size) if address != 0 => found(address, u64::from(size), true),
                    View::Shader(..) | View::Placed(false, ..) => {
                        if let Some((address, len)) = crate::descriptor::host::buffer_range(&view).filter(|&(a, l)| a != 0 && l != 0) {
                            found(address, len, false);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    pub(super) fn raster_area_for_capture(&self) -> RasterAreaSnapshot {
        let viewport = |v: &Viewport| ViewportSnapshot {
            x: v.top_left_x,
            y: v.top_left_y,
            width: v.width,
            height: v.height,
            min_depth: v.min_depth,
            max_depth: v.max_depth,
        };
        let scissor = |r: &Rect| ScissorSnapshot { left: r.left, top: r.top, right: r.right, bottom: r.bottom };
        RasterAreaSnapshot { viewports: self.viewports.iter().map(viewport).collect(), scissors: self.scissors.iter().map(scissor).collect() }
    }
}
