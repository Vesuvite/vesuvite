//! Host pipelines for title pipelines (decision 0007, step 3): the
//! title's graphics state with the translated shaders, under a root
//! signature of our own that the translated shaders' bindings define
//! (`vesuvite_shader::emit`): per stage one block of root constants for the
//! user data, root views for the title's root views, static samplers for
//! the immediate samplers, and directly indexed heaps.

use std::sync::Arc;

use vesuvite_core::faults::{FaultCounter, FaultKind};

use super::interface::{self, Layout, PipelineLayout};
use super::{Shader, Translated};
use crate::host::host;

mod graphics;
#[allow(unused_imports)]
pub use graphics::*;

/// One input element: vertex buffer slot, byte offset, format.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Input {
    pub(crate) slot: u32,
    pub(crate) offset: u32,
    pub(crate) format: u32,
    pub(crate) per_instance: bool,
}

/// The console's own primitive topology types.
const RECTANGLES: i32 = 19;

pub(crate) struct SpirvStageMeta {
    pub(crate) user_data: Vec<vesuvite_shader::emit::UserData>,
    pub(crate) user_data_dwords: u32,
    pub(crate) uses_bda_user_data: bool,
    pub(crate) root_bindings: Vec<vesuvite_shader::emit_spirv::RootBinding>,
    pub(crate) rtas_mask: u8,
    pub(crate) rt_instances_mask: u8,
    pub(crate) is_pixel: bool,
    pub(crate) workgroup_size: Option<[u32; 3]>,
}

/// One stage of a host pipeline and where its bindings go.
pub(crate) struct Stage {
    pub(crate) shader: Arc<Shader>,
    /// The root parameter of its user data, and its size in dwords.
    pub(crate) user_data: Option<(u32, u32)>,
    /// Root parameters of its root views: (title root parameter, ours).
    pub(crate) root_cbvs: Vec<(u8, u32)>,
    pub(crate) root_srvs: Vec<(u8, u32)>,
    /// Root UAVs: one-view tables.
    pub(crate) root_uavs: Vec<(u8, u32)>,
    /// Its replacement picks structures from the view heap
    /// (`crate::shader_replace::heap_structures`): each bind keeps what the
    /// heap's structure slots show (`crate::rt::heap_structures`).
    pub(crate) heap_structures: bool,
    /// The stage runs its program's quad mask variant (`Shader::ps_translated`).
    pub(crate) quad: bool,
    pub(crate) dual_src: bool,
    /// What a bind reads of the stage's program ([`Plan`]).
    pub(crate) plan: Plan,
    pub(crate) spv: SpirvStageMeta,
}

/// What a bind of a stage reads of its program alone, laid out once when
/// the host pipeline is made (`crate::draw`'s `bind` and `table_lists`).
pub(crate) struct Plan {
    /// It reads its view tables through lists (`t<SLOT_TABLES>`).
    pub(crate) lists: bool,
    /// It reads title memory by address (`t<SLOT_MEMORY>`); it traces a
    /// host structure (a structure view's root SRV).
    pub(crate) memory: bool,
    pub(crate) structures: bool,
    /// The root SRV slots whose raw view's early bytes the shader adds
    /// (`USER_VIEW_BIAS`), one bit per slot.
    pub(crate) biased: [u64; 4],
    /// The user-data entry that holds structure view k's title address:
    /// (root parameter, dword).
    pub(crate) structure_user: [Option<(u8, u32)>; vesuvite_shader::emit::sites::RTAS_VIEWS as usize],
    /// The used-resource entries read through tables.
    pub(crate) table_used: Vec<vesuvite_shader::UsedResource>,
    /// The tables whose user-data dword the stage reads or whose entries it
    /// names, by root parameter in order.
    pub(crate) tables: Vec<TablePlan>,
}

/// One table of a [`Plan`].
pub(crate) struct TablePlan {
    pub(crate) slot: u8,
    /// Its used-resource entries.
    pub(crate) used: Vec<vesuvite_shader::UsedResource>,
    /// The kind the stage names entry k as (its first used-resource entry
    /// there), for k up to the highest entry it names.
    pub(crate) named: Vec<Option<vesuvite_shader::ResourceType>>,
    /// The entries it names, a bit each (entry k: bit k % 64 of word
    /// k / 64): what a bind tests a list's owed entries against.
    pub(crate) named_bits: Vec<u64>,
    /// The views it picks by a root constant (`root_indexed_views`).
    pub(crate) indexed: Vec<vesuvite_shader::emit_spirv::RootIndexedView>,
    /// The entries the shader moves halves through (`half_views`), in order,
    /// each once; and their dwords as the shader gives them.
    pub(crate) halves: Vec<u32>,
    pub(crate) half_dwords: Vec<u32>,
    /// The entries whose dword the shader takes as a view's slot alone
    /// (`slot_views`), as bits (entry k is bit k % 64 of word k / 64);
    /// `every_slot`: every entry of the table. At the others a buffer
    /// view's bytes may be named by their place.
    pub(crate) slot_bits: Vec<u64>,
    pub(crate) every_slot: bool,
    /// The constant views in the table the shader reads (`constant_reads`):
    /// dword of the view, end of its reads at fixed offsets, reads at
    /// computed ones. Diagnostics builds.
    #[cfg(feature = "diagnostics")]
    pub(crate) constant_reads: Vec<(u32, u32, u32)>,
}

impl Plan {
    fn of(t: &Translated) -> Plan {
        use vesuvite_shader::RootType;
        use vesuvite_shader::emit::{SLOT_MEMORY, SLOT_TABLES, USER_VIEW_BIAS, sites};
        let host = &t.host;
        let mut biased = [0u64; 4];
        for u in host.user_data.iter().filter(|u| u.root == RootType::Other(USER_VIEW_BIAS)) {
            biased[usize::from(u.slot / 64)] |= 1 << (u.slot % 64);
        }
        let mut structure_user = [None; sites::RTAS_VIEWS as usize];
        for (k, user) in structure_user.iter_mut().enumerate() {
            *user = host
                .user_data
                .iter()
                .find(|u| u.root == RootType::Other(sites::USER_RTAS + k as u32))
                .map(|u| (u.slot, u.dword));
        }
        let table_used: Vec<_> = t.used.iter().filter(|u| u.root == RootType::Table).copied().collect();
        let mut slots: Vec<u8> = host
            .user_data
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .chain(table_used.iter().map(|u| u.slot))
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let tables = slots
            .into_iter()
            .map(|slot| {
                let used: Vec<_> = table_used.iter().filter(|u| u.slot == slot).copied().collect();
                let mut named = Vec::new();
                for u in &used {
                    let k = (u.table_offset_dwords / 8) as usize;
                    if named.len() <= k {
                        named.resize(k + 1, None);
                    }
                    named[k].get_or_insert(u.kind);
                }
                let mut named_bits = vec![0u64; named.len().div_ceil(64)];
                for (k, _) in named.iter().enumerate().filter(|(_, kind)| kind.is_some()) {
                    named_bits[k / 64] |= 1 << (k % 64);
                }
                let half_dwords: Vec<u32> = host.half_views.iter().filter(|h| h.0 == slot).map(|h| h.1).collect();
                let mut halves: Vec<u32> = half_dwords.iter().map(|d| d / 8).collect();
                halves.sort_unstable();
                halves.dedup();
                TablePlan {
                    slot,
                    used,
                    named,
                    named_bits,
                    indexed: host.root_indexed_views.iter().filter(|v| v.table_slot == slot).copied().collect(),
                    halves,
                    half_dwords,
                    slot_bits: {
                        let mut bits = Vec::new();
                        for v in host.slot_views.iter().filter(|v| v.0 == slot && v.1 != vesuvite_shader::emit::EVERY_ENTRY) {
                            let at = v.1 as usize / 64;
                            if bits.len() <= at {
                                bits.resize(at + 1, 0u64);
                            }
                            bits[at] |= 1 << (v.1 % 64);
                        }
                        bits
                    },
                    every_slot: host.slot_views.contains(&(slot, vesuvite_shader::emit::EVERY_ENTRY)),
                    #[cfg(feature = "diagnostics")]
                    constant_reads: host
                        .constant_reads
                        .iter()
                        .filter(|r| r.0 == slot)
                        .map(|&(_, dword, end, computed)| (dword, end, computed))
                        .collect(),
                }
            })
            .collect();
        Plan {
            lists: host.root_srvs.contains(&SLOT_TABLES),
            memory: host.root_srvs.contains(&SLOT_MEMORY),
            structures: host.root_srvs.iter().any(|&s| (sites::SLOT_RTAS..sites::SLOT_RTAS + sites::RTAS_VIEWS).contains(&s)),
            biased,
            structure_user,
            table_used,
            tables,
        }
    }

    /// Whether the shader adds the early bytes of root SRV `slot`'s raw view.
    pub(crate) fn biased(&self, slot: u8) -> bool {
        self.biased[usize::from(slot / 64)] & 1 << (slot % 64) != 0
    }
}

impl Stage {
    pub(crate) fn translated(&self) -> &Translated {
        self.shader
            .ps_translated(self.quad, self.dual_src)
            .expect("host pipelines are made from translated shaders")
    }
}

pub(crate) struct HostPipeline {
    pub(crate) compute: bool,
    pub(crate) mesh: bool,
    pub(crate) id: vesuvite_gpu_abi::PipelineId,
    /// How it is bound; the push plan of a pipeline that reads records.
    pub(crate) layout: PipelineLayout,
    pub(crate) stages: Vec<Stage>,
    pub(crate) slots: u32,
    pub(crate) inputs: Vec<Input>,
    pub(crate) rects: bool,
    pub(crate) name: String,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) state: String,
    pub(crate) samples: u32,
    pub(crate) sample_mask: u32,
    pub(crate) quad_stage: bool,
    pub(crate) graphics: Option<Arc<GraphicsState>>,
    pub(crate) card_name: std::sync::OnceLock<&'static str>,
    /// What binds work out of it at the first one.
    pub(crate) of_binds: crate::draw::OfPipeline,
}

#[cfg(test)]
impl HostPipeline {
    /// Pipeline `id` of the backend's as the draw code knows it: by its state alone.
    pub(crate) fn test_graphics(id: vesuvite_gpu_abi::PipelineId, name: &str, graphics: GraphicsState) -> Self {
        Self {
            compute: false,
            mesh: false,
            id,
            layout: crate::pipeline::interface::tests::a_layout(false),
            stages: Vec::new(),
            slots: 0,
            inputs: Vec::new(),
            rects: false,
            name: name.to_owned(),
            state: String::new(),
            samples: 1,
            sample_mask: u32::MAX,
            quad_stage: false,
            graphics: Some(Arc::new(graphics)),
            card_name: std::sync::OnceLock::new(),
            of_binds: Default::default(),
        }
    }
}

impl HostPipeline {
    pub(crate) fn to_veprof_graphics_snapshot(
        &self,
    ) -> Option<vesuvite_perf_format::v1::GraphicsPipelineStateSnapshot> {
        let g = self.graphics.as_deref()?;
        let mut snap = g.to_veprof_snapshot();
        let quad = self.quad_stage || self.stages.iter().any(|s| s.quad);
        snap.sample_mask = if quad { u32::MAX } else { self.sample_mask };
        snap.sample_count = self.samples.max(1);
        if self.mesh {
            snap.input_layout.clear();
        }
        let eff_blend = graphics::host_blend_abi(&g.blend, &g.targets);
        snap.blend = Some(graphics::blend_to_veprof_snapshot(&eff_blend));
        if let Some(ds_snap) = snap.depth_stencil.as_mut()
            && let Some(h) = crate::host::host_if_initialized()
        {
            ds_snap.depth_bounds_test_enable = g.depth_bounds && h.depth_bounds();
        }
        Some(snap)
    }
}

impl Drop for HostPipeline {
    fn drop(&mut self) {
        if let Some(h) = host() {
            h.retire_pipeline(self.id);
        } else if let Some(b) = crate::backend::backend() {
            b.destroy_pipeline(self.id);
        }
    }
}

static NOT_MADE: FaultCounter = FaultCounter::new(FaultKind::Count, "gpu.pipeline", "not_made")
    .what("pipelines the title created and that no host pipeline is made of, each counted once a reason");

/// Says and counts a pipeline that gets no host pipeline.
fn refuse<T>(reason: &'static str, key: Option<&str>, shaders: &[Arc<Shader>]) -> Option<T> {
    note_not_made(reason, key, shaders);
    None
}

/// Once for each reason of a pipeline, with its key and shaders; whether this was the first time.
pub(in crate::pipeline) fn note_not_made(reason: &'static str, key: Option<&str>, shaders: &[Arc<Shader>]) -> bool {
    static SEEN: std::sync::Mutex<Option<std::collections::HashSet<blake3::Hash>>> = std::sync::Mutex::new(None);
    let named = blake3::hash(format!("{reason} {key:?} {shaders:?}").as_bytes());
    let new = SEEN.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(named);
    if new {
        let nth = NOT_MADE.hit();
        tracing::warn!(key, ?shaders, reason, nth, "host pipeline: none for this pipeline");
    }
    new
}

mod stages;
#[allow(unused_imports)]
pub use stages::*;

mod build;
#[allow(unused_imports)]
pub use build::*;

pub(crate) mod sidecar;

#[cfg(test)]
pub(in crate::pipeline) mod tests;

#[cfg(test)]
pub(crate) mod captured_shader_tests;

#[cfg(test)]
mod veprof_snapshot_tests {
    use std::sync::{Arc, OnceLock};

    use vesuvite_gpu_abi::{DxgiFormat, InputElement, PipelineId};

    use super::{GraphicsState, HostPipeline};

    fn make_host_pipeline(
        graphics: Option<Arc<GraphicsState>>,
        mesh: bool,
        quad_stage: bool,
        samples: u32,
        sample_mask: u32,
    ) -> HostPipeline {
        HostPipeline {
            compute: graphics.is_none(),
            mesh,
            id: PipelineId::from_parts(77, 1),
            layout: crate::pipeline::interface::tests::a_layout(false),
            stages: Vec::new(),
            slots: 0,
            inputs: Vec::new(),
            rects: false,
            name: "test_pso".to_owned(),
            state: String::new(),
            samples,
            sample_mask,
            quad_stage,
            graphics,
            card_name: OnceLock::new(),
            of_binds: Default::default(),
        }
    }

    #[test]
    fn quad_host_pipeline_overrides_zero_sample_mask_and_effective_state() {
        let mut g = GraphicsState::default();
        g.sample_mask = 0;
        g.samples.count = 0;
        g.targets.num_render_targets = 2;
        g.targets.rt_formats[0] = DxgiFormat(42);
        g.targets.rt_formats[1] = DxgiFormat(28);
        g.blend.independent_blend_enable = 0;
        g.blend.render_target[0].blend_enable = 1;
        g.blend.render_target[0].src_blend = 5;
        g.blend.render_target[0].dest_blend = 6;
        g.blend.render_target[0].blend_op = 2;
        g.blend.render_target[0].src_blend_alpha = 7;
        g.blend.render_target[0].dest_blend_alpha = 8;
        g.blend.render_target[0].blend_op_alpha = 3;
        g.blend.render_target[0].logic_op = 9;
        g.blend.render_target[0].render_target_write_mask = 0x5;
        // Ignored title target[1] fields must be overwritten by target[0] when host_blend_abi enables independent_blend.
        g.blend.render_target[1].blend_enable = 0;
        g.blend.render_target[1].src_blend = 1;
        g.blend.render_target[1].dest_blend = 1;
        g.blend.render_target[1].blend_op = 1;
        g.blend.render_target[1].src_blend_alpha = 1;
        g.blend.render_target[1].dest_blend_alpha = 1;
        g.blend.render_target[1].blend_op_alpha = 1;
        g.blend.render_target[1].logic_op = 4;
        g.blend.render_target[1].render_target_write_mask = 0x1;
        g.inputs.push(InputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            format: DxgiFormat(6),
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        });
        let g_arc = Arc::new(g);

        let quad_hp = make_host_pipeline(Some(Arc::clone(&g_arc)), false, true, 1, 0);
        let snap = quad_hp.to_veprof_graphics_snapshot().expect("graphics snapshot");
        assert_eq!(snap.sample_mask, u32::MAX);
        assert_eq!(snap.sample_count, 1);
        let blend = snap.blend.expect("blend");
        assert!(blend.independent_blend);
        assert!(!blend.targets[0].blend_enable);
        assert!(blend.targets[1].blend_enable);
        assert_eq!(blend.targets[1].src_blend, 5);
        assert_eq!(blend.targets[1].dst_blend, 6);
        assert_eq!(blend.targets[1].blend_op, 2);
        assert_eq!(blend.targets[1].src_blend_alpha, 7);
        assert_eq!(blend.targets[1].dst_blend_alpha, 8);
        assert_eq!(blend.targets[1].blend_op_alpha, 3);
        assert_eq!(blend.targets[1].logic_op, 9);
        assert_eq!(blend.targets[1].write_mask, 0x5);

        let mesh_hp = make_host_pipeline(Some(Arc::clone(&g_arc)), true, false, 4, 0x5);
        let mesh_snap = mesh_hp.to_veprof_graphics_snapshot().expect("mesh snapshot");
        assert_eq!(mesh_snap.sample_mask, 0x5);
        assert_eq!(mesh_snap.sample_count, 4);
        assert!(mesh_snap.input_layout.is_empty());

        let compute_hp = make_host_pipeline(None, false, false, 1, u32::MAX);
        assert!(compute_hp.to_veprof_graphics_snapshot().is_none());
    }
}
