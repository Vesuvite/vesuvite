//! The records modules of captured cases, by the same options as the lists' but for the interface.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use vesuvite_shader::FloatContract;
use vesuvite_shader::emit_spirv::SpirvShader;

use crate::gpu::records_host::memory::k_high_of;

use super::super::catalog::ShaderCatalog;
use super::super::translate::{
    SPIRV_VAL_ENV, StageFailure, TranslationKey, TranslatorScopeGuard, check_compute_derivatives, generated_geometry_wave, link_pixel, lock_translator, loop_cap_evidence_from_provenance,
    reflect_workgroup_size, resolve_stage_wave, translate_stage,
};
use super::super::types::{CaseId, Loops, Stage1Candidate, StageRole, TargetDeviceProfile};
use super::plan::{RecordsSet, RecordsStage};

/// The records form of each case's stages, or why the pipeline would stay on the lists.
pub type Sets = BTreeMap<CaseId, Result<RecordsSet, String>>;

/// Which stages are translated with the check of view heap picks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CheckPicks {
    /// The stage before the pixels, or the compute program.
    pub first: bool,
    pub pixel: bool,
}

impl CheckPicks {
    pub fn parse(raw: Option<&str>) -> Result<Self, String> {
        match raw {
            None | Some("none") => Ok(Self::default()),
            Some("first") => Ok(Self { first: true, pixel: false }),
            Some("pixel") => Ok(Self { first: false, pixel: true }),
            Some("both") => Ok(Self { first: true, pixel: true }),
            Some(other) => Err(format!("none, first, pixel or both, got {other:?}")),
        }
    }

    pub fn any(self) -> bool {
        self.first || self.pixel
    }

    fn of(self, role: StageRole) -> bool {
        if role == StageRole::Pixel { self.pixel } else { self.first }
    }
}

fn text(e: StageFailure) -> String {
    match e {
        StageFailure::Unsupported(e) => format!("refused: {e}"),
        StageFailure::Hard(e) => e,
    }
}

pub fn translate(candidates: &[Stage1Candidate], shaders: &ShaderCatalog, profile: &TargetDeviceProfile, contract: FloatContract, check: CheckPicks) -> Sets {
    let report = vesuvite_shader::emit::loop_report();
    let keys_of = |c: &Stage1Candidate| -> Vec<(StageRole, TranslationKey)> {
        let key = |&(role, hash): &(StageRole, u64)| (role, TranslationKey::for_stage(c, role, hash, profile, report, contract).under_records(check.of(role)));
        c.stage_hashes.iter().map(key).collect()
    };
    let keys: Vec<TranslationKey> = candidates.iter().flat_map(|c| keys_of(c).into_iter().map(|k| k.1)).collect::<BTreeSet<_>>().into_iter().collect();
    let held = lock_translator();
    let scope = TranslatorScopeGuard::enter(&held);
    let made = crate::gpu::parallel_map(&keys, |_, key| translate_stage(*key, shaders).map_err(text).and_then(|s| {
        let (_, any, reported) = loop_cap_evidence_from_provenance(&s.provenance)?;
        Ok((s.shader, Loops { any, reported }))
    }));
    drop(scope);
    drop(held);
    let made: HashMap<TranslationKey, Result<(SpirvShader, Loops), String>> = keys.into_iter().zip(made).collect();
    let sets = crate::gpu::parallel_map(candidates, |_, c| {
        let mut stages = Vec::new();
        for (role, key) in keys_of(c) {
            let (shader, loops) = made[&key].as_ref().map_err(Clone::clone)?;
            stages.push((role, key.shader_hash, shader, *loops));
        }
        assemble(&stages, c.rect_list_gs_needed, profile)
    });
    candidates.iter().map(|c| c.case_id.clone()).zip(sets).collect()
}

/// Links the stages of one pipeline as the lists' are linked.
pub fn assemble(stages: &[(StageRole, u64, &SpirvShader, Loops)], rect_list: bool, profile: &TargetDeviceProfile) -> Result<RecordsSet, String> {
    let of = |pixel: bool| stages.iter().find(|s| (s.0 == StageRole::Pixel) == pixel);
    let pixel = of(true).map(|s| s.2);
    let first_outputs = of(false).map_or(Vec::new(), |(_, _, first, _)| first.output_semantics.iter().chain(&first.prim_output_semantics).cloned().collect());
    let mut set = RecordsSet { stages: Vec::new(), rect_list_gs_words: None, stage_waves: BTreeMap::new(), first_outputs, k_high: k_high_of(profile.vendor_id) };
    for &(role, shader_hash, shader, loops) in stages {
        check_compute_derivatives(&shader.spirv, profile).map_err(text)?;
        let spirv_words = match of(false) {
            Some(&(first, _, producer, _)) if role == StageRole::Pixel => link_pixel(producer, shader, first == StageRole::Mesh).map_err(text)?,
            _ => shader.spirv.clone(),
        };
        let named = |e: String| format!("{shader_hash:016x}: {e}");
        let workgroup = reflect_workgroup_size(&spirv_words).map_err(named)?;
        set.stage_waves.insert(role, resolve_stage_wave(profile, role, shader.required_subgroup_size, workgroup).map_err(named)?);
        set.stages.push(RecordsStage {
            role,
            shader_hash,
            spirv_words,
            plan: shader.push_plan.clone().ok_or_else(|| named("translated for the records interface, and has no push plan".into()))?,
            static_samplers: shader.static_samplers.clone(),
            required_subgroup_size: shader.required_subgroup_size,
            loops,
        });
    }
    if rect_list {
        let Some(&(StageRole::Vertex, _, vertex, _)) = of(false) else { return Err("a rectangle stage without a vertex stage".into()) };
        let words = vesuvite_shader::emit_spirv::rect_list_gs_for_spirv(vertex, pixel).map_err(|e| format!("rectangle stage: {e}"))?;
        vesuvite_shader::spirv_val::validate_words(&words, SPIRV_VAL_ENV).map_err(|e| format!("rectangle stage: {e}"))?;
        set.rect_list_gs_words = Some(words);
        set.stage_waves.insert(StageRole::Geometry, generated_geometry_wave(profile)?);
    }
    Ok(set)
}
