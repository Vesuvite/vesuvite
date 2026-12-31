//! What a stage translated for the records interface asks of a capture, in the terms every case is admitted and planned by. Its module names no user data of its own: the push plan says what it takes from the title, and the console's root layout where the title set it.

use std::collections::{BTreeMap, BTreeSet};

use vesuvite_gpu_abi::push_plan::{Kind, QUAD_MASK_AT, RootKind, StagePlan};
use vesuvite_shader::emit::{USER_QUAD_MASK, UserData};
use vesuvite_shader::emit_spirv::{RootBinding, RootDescKind};
use vesuvite_shader::v2::ir::DescKind;
use vesuvite_shader::{ProvenanceArm, ResourceType, RootType, UsedResource, VerifiedProvenance};

use crate::gpu::records_host::addresses::push_words_read;
use crate::gpu::records_host::memory::k_high_of;

use super::super::admit::{NATIVE_LAYOUT_CONSTANTS, NATIVE_LAYOUT_TABLE};
use super::super::types::{StageRole, TargetDeviceProfile, TranslatedStageModule, TranslatedStageSet};
use super::plan::{RecordsSet, RecordsStage};

pub struct Asked {
    pub user_data: Vec<UserData>,
    pub root_bindings: Vec<RootBinding>,
    /// Entries of view tables the host takes something from.
    pub table_slots: BTreeSet<(u8, u32)>,
    /// The start of a view inside its descriptor counts, and its stride.
    pub shifts: bool,
    pub strides: bool,
    pub ray_structures: bool,
}

/// Where a capture has the title's words: `layout` by kind, root slot and dword.
pub fn asked(plan: &StagePlan, spirv: &[u32], layout: &BTreeMap<(u8, u8, u32), u32>, host_words: u32, resources: &[UsedResource], provenance: &VerifiedProvenance) -> Result<Asked, String> {
    let read = push_words_read(spirv)?;
    let native = |tag: u8, slot: u8, dword: u32| layout.get(&(tag, slot, dword)).copied().ok_or_else(|| format!("dword {dword} of root parameter {slot} is not in the console's root layout"));
    let (mut user_data, mut root_bindings) = (Vec::new(), Vec::new());
    for root in &plan.roots {
        let slot = root.slot;
        let of_plan = plan.persistent == Some(slot) || plan.words.iter().any(|w| w.slot == slot);
        let mut reads = (0..u32::from(root.kind.words())).filter(|&d| read.contains(&(u32::from(root.at) + d))).peekable();
        match root.kind {
            RootKind::Table if of_plan || reads.peek().is_some() => user_data.push(UserData { index: native(NATIVE_LAYOUT_TABLE, slot, 0)?, slot, root: RootType::Table, dword: 0 }),
            RootKind::Constants(_) => {
                for dword in reads {
                    user_data.push(UserData { index: native(NATIVE_LAYOUT_CONSTANTS, slot, dword)?, slot, root: RootType::Constants, dword });
                }
            }
            RootKind::View if reads.peek().is_some() => {
                let kinds: BTreeSet<RootDescKind> = resources.iter().filter(|u| u.root == RootType::Descriptor && u.slot == slot).filter_map(|u| kind_of(u.kind)).collect();
                if kinds.is_empty() {
                    return Err(format!("reads root view {slot}, which the console's program does not declare"));
                }
                root_bindings.extend(kinds.into_iter().map(|kind| RootBinding { kind, slot }));
            }
            RootKind::Table | RootKind::View => {}
        }
    }
    // Words that are no root parameter lie behind the console's, wherever a list bind had them.
    let mut host_word = host_words..;
    let mut host = |root| user_data.push(UserData { index: host_word.next().expect("endless"), slot: 0, root, dword: 0 });
    if read.contains(&u32::from(QUAD_MASK_AT)) {
        host(RootType::Other(USER_QUAD_MASK));
    }
    let picks = |sampler: bool| {
        let accesses = provenance.accesses.iter().flatten().filter(|a| (a.kind == DescKind::Sampler) == sampler);
        accesses.flat_map(|a| &a.arms).any(|arm| matches!(arm, ProvenanceArm::Heap { .. } | ProvenanceArm::HeapDynamic))
    };
    if picks(false) {
        host(RootType::ResourceHeap);
    }
    if picks(true) {
        host(RootType::SamplerHeap);
    }
    let has = |kind| plan.words.iter().any(|w| w.what.kind() == kind);
    Ok(Asked {
        user_data,
        root_bindings,
        table_slots: plan.words.iter().map(|w| (w.slot, u32::from(w.entry))).collect(),
        shifts: has(Kind::Slot) || plan.persistent.is_some() || picks(false),
        strides: has(Kind::Records) || plan.persistent.is_some() || picks(false),
        ray_structures: has(Kind::CardAddress),
    })
}

fn kind_of(kind: ResourceType) -> Option<RootDescKind> {
    match kind {
        ResourceType::Cbv => Some(RootDescKind::Cbv),
        ResourceType::Srv => Some(RootDescKind::Srv),
        ResourceType::Uav => Some(RootDescKind::Uav),
        _ => None,
    }
}

/// The stages of a set translated for records; `None` for one of the lists. A mixture is a fault.
pub fn set_of(translated: &TranslatedStageSet, profile: &TargetDeviceProfile) -> Result<Option<RecordsSet>, String> {
    let with = translated.stages.iter().filter(|s| s.requirements.push_plan.is_some()).count();
    if with == 0 {
        return Ok(None);
    }
    let stage = |s: &TranslatedStageModule| {
        let plan = s.requirements.push_plan.clone().ok_or_else(|| format!("{:?} {:016x} has no push plan, and another stage has", s.role, s.shader_hash))?;
        Ok::<_, String>(RecordsStage { role: s.role, shader_hash: s.shader_hash, spirv_words: s.spirv_words.clone(), plan, static_samplers: s.static_samplers.clone(), required_subgroup_size: s.required_subgroup_size, loops: s.loops() })
    };
    let first = translated.stages.iter().find(|s| s.role != StageRole::Pixel).map(|s| &s.requirements);
    Ok(Some(RecordsSet {
        stages: translated.stages.iter().map(stage).collect::<Result<_, _>>()?,
        rect_list_gs_words: translated.rect_list_gs_words.clone(),
        stage_waves: translated.stage_waves.clone(),
        first_outputs: first.map_or(Vec::new(), |r| r.output_semantics.iter().chain(&r.prim_output_semantics).cloned().collect()),
        k_high: k_high_of(profile.vendor_id),
    }))
}
