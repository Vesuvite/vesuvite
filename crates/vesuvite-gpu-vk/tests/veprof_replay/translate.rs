use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Mutex, MutexGuard, OnceLock};

use ash::vk;
use vesuvite_gpu_vk::device::SubgroupSizeControlCaps;
use vesuvite_shader::emit;
use vesuvite_shader::emit_spirv::types::{dec, dim, exec_mode, op, storage};
use vesuvite_shader::emit_spirv::{
    BIND_SAMPLED_IMAGE, BIND_SAMPLER_HEAP, BIND_STORAGE_BUFFER, BIND_STORAGE_IMAGE,
    BIND_STORAGE_TEXEL, BIND_TLAS, BIND_UNIFORM_TEXEL, GLOBAL_OFF_MEMORY, GLOBAL_OFF_POOL,
    GLOBAL_OFF_RT_COUNTS, GLOBAL_OFF_SHIFTS, GLOBAL_OFF_STRIDES, PC_OFF_GLOBALS_BDA, PsQuads,
    SET_BINDLESS, SpirvOptions, SpirvShader, Substitution,
};
use vesuvite_shader::v2::ir::{AccessRole, DescKind, ImageDim, Width};
use vesuvite_shader::{
    AccessProvenance, Container, FloatContract, FourCC, HwStage, NativeProgram, ProvenanceArm,
    ResourceType, RootType, SelectFailure, ShaderError, UsedResource, VerifiedProvenance,
};

use super::catalog::ShaderCatalog;
use super::host_float::{HostFloatOptions, attest_host_float};

// The one float-contract predicate shared with the oracle and gfx1036 binaries; the rest of its surface is unused here.
#[allow(dead_code)]
#[path = "../gfx1036_isa_matrix/selector.rs"]
mod selector;
pub use super::types::Set0Access;
use super::types::{
    CaseId, DiffHeapCompat, ImageBindingUsage, LoopCapProvenance, ProvenSlot, REPLAY_LOOP_REPORT_SLOT,
    REPLAY_NULL_SLOT, REPLAY_TITLE_NULL, REPLAY_VIEW_NULL, ReflectedImageAccess, ReplayHeapLayout,
    Stage1Candidate,
    StageCombo, StageRole, StageWaveEvidence, TargetDeviceProfile, TargetId,
    TranslatedStageModule, TranslatedStageRequirements, TranslatedStageSet, TranslationOutcome,
};

pub const SPIRV_VAL_ENV: &str = "vulkan1.3";

const OP_EXECUTION_MODE_ID: u16 = 331;
const MODE_LOCAL_SIZE_ID: u32 = 38;

static TRANSLATE_LOCK: Mutex<()> = Mutex::new(());

pub fn lock_translator() -> MutexGuard<'static, ()> {
    TRANSLATE_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TranslatorGlobals {
    pub title_limit: u32,
    pub heap_limit: u32,
}

static INSTALLED: Mutex<TranslatorGlobals> = Mutex::new(TranslatorGlobals { title_limit: 0, heap_limit: 0 });

impl TranslatorGlobals {
    pub fn current() -> Self {
        *INSTALLED.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn install(self) {
        *INSTALLED.lock().unwrap_or_else(|e| e.into_inner()) = self;
    }
}

pub struct TranslatorScopeGuard<'a> {
    _held: &'a MutexGuard<'static, ()>,
    prior: TranslatorGlobals,
}

impl<'a> TranslatorScopeGuard<'a> {
    pub fn enter(held: &'a MutexGuard<'static, ()>) -> Self {
        Self::enter_with_limits(held, ReplayHeapLayout::default())
    }

    pub fn enter_with_limits(held: &'a MutexGuard<'static, ()>, layout: ReplayHeapLayout) -> Self {
        let prior = TranslatorGlobals::current();
        TranslatorGlobals { title_limit: layout.title_limit, heap_limit: layout.view_null }.install();
        Self { _held: held, prior }
    }
}

impl Drop for TranslatorScopeGuard<'_> {
    fn drop(&mut self) {
        self.prior.install();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TranslationKey {
    pub shader_hash: u64,
    pub quad_mask: bool,
    pub dual_src_blend: bool,
    pub maximal_reconvergence: bool,
    pub quad_control: bool,
    pub heap_image_dims: bool,
    pub host_wave: u32,
    pub target_pinnable: u32,
    pub pin32_stages: u32,
    pub pin64_stages: u32,
    pub loop_report_enabled: bool,
    /// `FloatContract::NvObservation`; part of the key so relaxed and exact translations never share a slot (`FloatContract` is not `Ord`).
    pub relaxed_float: bool,
    pub robust_ssbo_loads: bool,
    /// `DriverFloats::bits`, which is `Ord`.
    pub driver_floats: u8,
    pub host_float: HostFloatOptions,
    pub compute_full_subgroups: bool,
    pub max_compute_shared_bytes: u32,
    pub max_compute_wg_x: u32,
    pub max_compute_invocations: u32,
    pub mesh_full_subgroups: bool,
    pub max_mesh_shared_bytes: u32,
    pub max_mesh_wg_x: u32,
    pub max_mesh_invocations: u32,
    pub compute_derivative_quads: bool,
    pub compute_derivative_linear: bool,
    pub zero_init_workgroup_memory: bool,
    pub title_limit: u32,
    pub view_null: u32,
    pub records: bool,
    /// Upper word of the records' addresses on the target; 0 on lists.
    pub k_high: u32,
    pub check_picks: bool,
}

pub fn robust_ssbo_loads_env() -> Option<&'static str> {
    static ENV: OnceLock<Option<String>> = OnceLock::new();
    ENV.get_or_init(|| std::env::var(super::vk_device::ENV_VK_ROBUST_SSBO_LOADS).ok()).as_deref()
}

pub fn robust_ssbo_loads_for(profile_admits_d3: bool, env_val: Option<&str>) -> bool {
    profile_admits_d3 && super::vk_device::parse_robust_ssbo_loads_env(env_val)
}

pub fn attest_robust_ssbo_loads(selected: &vesuvite_shader::Selected, requested: bool) -> Result<(), String> {
    match selected.translation_identity.as_ref() {
        None => Err("v2 translation carries no identity to attest robust_ssbo_loads".into()),
        Some(id) if id.options.robust_ssbo_loads != requested => Err(format!(
            "requested robust_ssbo_loads={requested} but v2 translated robust_ssbo_loads={}",
            id.options.robust_ssbo_loads
        )),
        Some(_) => Ok(()),
    }
}

/// The float contract this process requests on `profile`: the selected compiler and `VSV_STRICT_FLOAT` applied.
pub fn run_float_contract(profile: &TargetDeviceProfile) -> FloatContract {
    selector::run_float_contract(profile.vendor_id, profile.target.expected_wave())
}

pub fn run_float_contracts(profiles: &BTreeMap<TargetId, TargetDeviceProfile>) -> BTreeMap<TargetId, FloatContract> {
    profiles.iter().map(|(&t, p)| (t, run_float_contract(p))).collect()
}

/// `contract` on every profile, independent of the process environment.
pub fn uniform_float_contracts(
    profiles: &BTreeMap<TargetId, TargetDeviceProfile>,
    contract: FloatContract,
) -> BTreeMap<TargetId, FloatContract> {
    profiles.keys().map(|&t| (t, contract)).collect()
}

impl TranslationKey {
    pub fn float_contract(self) -> FloatContract {
        if self.relaxed_float { FloatContract::NvObservation } else { FloatContract::Exact }
    }

    /// The key for one stage translated under the explicitly requested `float_contract`.
    pub fn for_stage(
        candidate: &Stage1Candidate,
        role: StageRole,
        shader_hash: u64,
        profile: &TargetDeviceProfile,
        loop_report_enabled: bool,
        float_contract: FloatContract,
    ) -> Self {
        let pixel = role == StageRole::Pixel;
        let caps = subgroup_caps(profile);
        let vendor = profile.pinnable_subgroup_stages.0;
        let host_wave = profile.target.expected_wave();
        Self {
            shader_hash,
            quad_mask: pixel && candidate.quad_mask_needed,
            dual_src_blend: pixel && candidate.dual_src_blend,
            maximal_reconvergence: profile.maximal_reconvergence,
            quad_control: profile.maximal_reconvergence && profile.quad_control,
            heap_image_dims: true,
            host_wave,
            target_pinnable: vendor,
            pin32_stages: vendor & caps.pin_stage_mask(32),
            pin64_stages: if host_wave >= 64 { vendor & caps.pin_stage_mask(64) } else { 0 },
            loop_report_enabled,
            relaxed_float: float_contract == FloatContract::NvObservation,
            robust_ssbo_loads: robust_ssbo_loads_for(profile.pipeline_robustness_ssbo2, robust_ssbo_loads_env()),
            driver_floats: profile.driver_floats.bits(),
            host_float: profile.host_float,
            compute_full_subgroups: profile.compute_full_subgroups,
            max_compute_shared_bytes: profile.max_compute_shared_memory_size,
            max_compute_wg_x: profile.max_compute_work_group_size[0],
            max_compute_invocations: profile.max_compute_work_group_invocations,
            mesh_full_subgroups: profile.compute_full_subgroups
                && profile.required_subgroup_size_stages.contains(vk::ShaderStageFlags::MESH_EXT),
            max_mesh_shared_bytes: profile.max_mesh_shared_memory_size,
            max_mesh_wg_x: profile.max_mesh_work_group_size[0],
            max_mesh_invocations: profile.max_mesh_work_group_invocations,
            // v2 declares only SPV_KHR_compute_shader_derivatives, so the KHR extension gates the feature bits (as creation.rs:793).
            compute_derivative_quads: profile.compute_derivatives_khr && profile.compute_derivative_quads,
            compute_derivative_linear: profile.compute_derivatives_khr && profile.compute_derivative_linear,
            zero_init_workgroup_memory: profile.zero_init_workgroup_memory,
            title_limit: candidate.heap_layout.title_limit,
            view_null: candidate.heap_layout.view_null,
            records: false,
            k_high: crate::gpu::records_host::memory::k_high_of(profile.vendor_id),
            check_picks: false,
        }
    }

    /// The same stage for the records interface; with `check_picks` it also reports its view heap picks ([`vesuvite_gpu_abi::pick_report`]).
    pub fn under_records(self, check_picks: bool) -> Self {
        Self { records: true, check_picks, ..self }
    }

    pub fn options(self) -> SpirvOptions {
        self.host_float.apply(SpirvOptions {
            float_contract: self.float_contract(),
            driver_floats: vesuvite_gpu_abi::DriverFloats::from_bits(self.driver_floats).expect("bits of a profile"),
            robust_ssbo_loads: self.robust_ssbo_loads,
            quad_mask: self.quad_mask,
            dual_src_blend: self.dual_src_blend,
            maximal_reconvergence: self.maximal_reconvergence,
            quad_control: self.quad_control,
            heap_image_dims: self.heap_image_dims,
            compute_derivative_group_quads: self.compute_derivative_quads,
            compute_derivative_group_linear: self.compute_derivative_linear,
            zero_init_workgroup_memory: self.zero_init_workgroup_memory,
            pinnable_subgroup_stages: Some(vesuvite_shader::emit_spirv::SubgroupPinStages(
                self.target_pinnable,
            )),
            pin32_stages: Some(vesuvite_shader::emit_spirv::SubgroupPinStages(self.pin32_stages)),
            pin64_stages: Some(vesuvite_shader::emit_spirv::SubgroupPinStages(self.pin64_stages)),
            compiler: selector::selected_compiler(),
            host_wave: Width::from_lanes(self.host_wave),
            compute: vesuvite_shader::ComputeLimits::stage_limits(
                self.compute_full_subgroups,
                self.max_compute_shared_bytes,
                self.max_compute_wg_x,
                self.max_compute_invocations,
                self.mesh_full_subgroups,
                self.max_mesh_shared_bytes,
                self.max_mesh_wg_x,
                self.max_mesh_invocations,
            ),
            interface: self.records.then_some(vesuvite_shader::ShaderInterface::Records { k_high: self.k_high }),
            check_picks: self.check_picks,
            ..SpirvOptions::default()
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StageFailure {
    Unsupported(String),
    Hard(String),
}

/// One stage translation and the compiler-verified provenance of the compiler that produced it.
#[derive(Debug)]
pub(super) struct SelectedStage {
    pub(super) shader: SpirvShader,
    loop_caps: LoopCapProvenance,
    pub(super) provenance: VerifiedProvenance,
}

pub(super) type StageResult = Result<SelectedStage, StageFailure>;

/// Translates under this process's float contracts (`run_float_contracts`).
pub fn translate_stage1_batch(
    candidates: &[Stage1Candidate],
    shaders: &ShaderCatalog,
    profiles: &BTreeMap<TargetId, TargetDeviceProfile>,
) -> BTreeMap<(CaseId, TargetId), TranslationOutcome> {
    translate_stage1_batch_with(candidates, shaders, profiles, &run_float_contracts(profiles))
}

/// Translates for the interface this process is asked for.
pub fn translate_stage1_batch_with(
    candidates: &[Stage1Candidate],
    shaders: &ShaderCatalog,
    profiles: &BTreeMap<TargetId, TargetDeviceProfile>,
    contracts: &BTreeMap<TargetId, FloatContract>,
) -> BTreeMap<(CaseId, TargetId), TranslationOutcome> {
    translate_stage1_batch_for(candidates, shaders, profiles, contracts, crate::gpu::records_host::on_records())
}

/// Translates each target under exactly `contracts[target]`, attested per stage; a target without a contract fails hard.
pub fn translate_stage1_batch_for(
    candidates: &[Stage1Candidate],
    shaders: &ShaderCatalog,
    profiles: &BTreeMap<TargetId, TargetDeviceProfile>,
    contracts: &BTreeMap<TargetId, FloatContract>,
    on_records: bool,
) -> BTreeMap<(CaseId, TargetId), TranslationOutcome> {
    let loop_report_enabled = emit::loop_report();
        let mut unique_keys: BTreeSet<TranslationKey> = BTreeSet::new();
    let mut assemblies: BTreeMap<AssemblyKey, Vec<CaseId>> = BTreeMap::new();
    let mut out = BTreeMap::new();
    for candidate in candidates {
        for (&target, profile) in profiles {
            let Some(&contract) = contracts.get(&target) else {
                let msg = format!("no float contract requested for {target}");
                out.insert((candidate.case_id.clone(), target), TranslationOutcome::HardFailure(msg));
                continue;
            };
            let stages: Vec<(StageRole, TranslationKey)> = candidate
                .stage_hashes
                .iter()
                .map(|&(role, hash)| {
                    let key = TranslationKey::for_stage(
                        candidate,
                        role,
                        hash,
                        profile,
                        loop_report_enabled,
                        contract,
                    );
                    let key = if on_records { key.under_records(false) } else { key };
                    unique_keys.insert(key);
                    (role, key)
                })
                .collect();
            let key = AssemblyKey {
                target,
                stage_combo: candidate.stage_combo,
                stages,
                rect_list_gs: candidate.rect_list_gs_needed,
            };
            assemblies
                .entry(key)
                .or_default()
                .push(candidate.case_id.clone());
        }
    }

    let mut by_layout: BTreeMap<ReplayHeapLayout, Vec<TranslationKey>> = BTreeMap::new();
    for key in unique_keys {
        let layout = ReplayHeapLayout {
            title_limit: key.title_limit,
            view_null: key.view_null,
            has_resource_heap: false,
        };
        by_layout.entry(layout).or_default().push(key);
    }
    let held = lock_translator();
    let mut translated: HashMap<TranslationKey, StageResult> = HashMap::new();
    for (layout, group_keys) in by_layout {
        let scope = TranslatorScopeGuard::enter_with_limits(&held, layout);
        let results = crate::gpu::parallel_map(&group_keys, |_, key| translate_stage(*key, shaders));
        drop(scope);
        for (key, res) in group_keys.into_iter().zip(results) {
            translated.insert(key, res);
        }
    }
    drop(held);

    let unique: Vec<(&AssemblyKey, &Vec<CaseId>)> = assemblies.iter().collect();
    let outcomes = crate::gpu::parallel_map(&unique, |_, (key, _)| {
        let profile = &profiles[&key.target];
        assemble(key, profile, &translated, shaders)
    });
    for ((key, cases), outcome) in unique.into_iter().zip(outcomes) {
        for case in cases {
            out.insert((case.clone(), key.target), outcome.clone());
        }
    }
    out
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct AssemblyKey {
    target: TargetId,
    stage_combo: StageCombo,
    stages: Vec<(StageRole, TranslationKey)>,
    rect_list_gs: bool,
}

pub fn verify_compiler_provenance(
    selected: &vesuvite_shader::Selected,
    provenance: &VerifiedProvenance,
) -> Result<(), String> {
    if !provenance.compiler_verified {
        return Err("v2 translation provenance is not compiler-verified".into());
    }
    if provenance.accesses.is_none() {
        return Err("v2 translation provenance is missing verified descriptor accesses".into());
    }
    if provenance.loop_cap_guards.is_none() {
        return Err("v2 translation provenance is missing verified loop-cap guards".into());
    }
    if selected.loop_caps != provenance.loop_caps {
        return Err(format!(
            "selected loop_caps {:?} != provenance loop_caps {:?}",
            selected.loop_caps, provenance.loop_caps
        ));
    }
    Ok(())
}

pub(super) fn translate_stage(key: TranslationKey, shaders: &ShaderCatalog) -> StageResult {
    let Some(dxbc) = shaders.get(key.shader_hash) else {
        return Err(StageFailure::Hard(format!(
            "shader {:016x} is not in the shader catalog",
            key.shader_hash
        )));
    };
    let (selected, provenance) = vesuvite_shader::translate_selected_with_provenance(
        dxbc,
        &key.options(),
        vesuvite_shader::Validation::Required,
    )
    .map_err(|e| match e.error {
        SelectFailure::Input(ShaderError::Unsupported { offset, what }) => StageFailure::Unsupported(
            format!("{:016x}: unsupported at {offset:#x}: {what}", key.shader_hash),
        ),
        _ => StageFailure::Hard(format!("{:016x}: {e}", key.shader_hash)),
    })?;
    verify_compiler_provenance(&selected, &provenance)
        .map_err(|e| StageFailure::Hard(format!("{:016x}: {e}", key.shader_hash)))?;
    let loop_caps = selected_loop_caps(&selected)
        .map_err(|e| StageFailure::Hard(format!("{:016x}: {e}", key.shader_hash)))?;
    selector::attest_float_contract(&selected, key.float_contract())
        .map_err(|e| StageFailure::Hard(format!("{:016x}: {e}", key.shader_hash)))?;
    attest_robust_ssbo_loads(&selected, key.robust_ssbo_loads)
        .map_err(|e| StageFailure::Hard(format!("{:016x}: {e}", key.shader_hash)))?;
    attest_host_float(&selected, key.host_float)
        .map_err(|e| StageFailure::Hard(format!("{:016x}: {e}", key.shader_hash)))?;
    let translated = selected.translated;
    if let Substitution::Failed(e) = &translated.substitution {
        return Err(StageFailure::Hard(format!(
            "{:016x}: site substitution fell back after: {e}",
            key.shader_hash
        )));
    }
    if let PsQuads::FellBack(e) = &translated.ps_quads {
        return Err(StageFailure::Hard(format!(
            "{:016x}: pixel live quads fell back after: {e}",
            key.shader_hash
        )));
    }
    vesuvite_shader::spirv_val::validate(translated.shader.spirv_bytes(), SPIRV_VAL_ENV)
        .map_err(|e| StageFailure::Hard(format!("{:016x}: spirv-val: {e}", key.shader_hash)))?;
    Ok(SelectedStage {
        shader: translated.shader,
        loop_caps,
        provenance,
    })
}

/// The `Selected` invariants the replay relies on: the selected compiler ran with an identity, so its emitted caps are authoritative.
fn selected_loop_caps(selected: &vesuvite_shader::Selected) -> Result<LoopCapProvenance, String> {
    selector::check_provenance(selected, selector::selected_compiler())?;
    Ok(LoopCapProvenance::Emitted(selected.loop_caps.clone()))
}

fn hw_stage_of(role: StageRole) -> Option<HwStage> {
    match role {
        StageRole::Compute => Some(HwStage::Cs),
        StageRole::Vertex => Some(HwStage::Vs),
        StageRole::Mesh => Some(HwStage::Ms),
        StageRole::Pixel => Some(HwStage::Ps),
        StageRole::Geometry => None,
    }
}

fn assemble(
    key: &AssemblyKey,
    profile: &TargetDeviceProfile,
    translated: &HashMap<TranslationKey, StageResult>,
    shaders: &ShaderCatalog,
) -> TranslationOutcome {
    match assemble_inner(key, profile, translated, shaders) {
        Ok(set) => TranslationOutcome::Ok(set),
        Err(StageFailure::Unsupported(msg)) => TranslationOutcome::Unsupported(msg),
        Err(StageFailure::Hard(msg)) => TranslationOutcome::HardFailure(msg),
    }
}

fn assemble_inner(
    key: &AssemblyKey,
    profile: &TargetDeviceProfile,
    translated: &HashMap<TranslationKey, StageResult>,
    shaders: &ShaderCatalog,
) -> Result<TranslatedStageSet, StageFailure> {
    let roles: Vec<StageRole> = key.stages.iter().map(|&(r, _)| r).collect();
    if StageCombo::from_roles(&roles) != Some(key.stage_combo) {
        return Err(StageFailure::Hard(format!(
            "stage roles {roles:?} do not form {:?}",
            key.stage_combo
        )));
    }
    let mut unsupported = None;
    let mut stages: Vec<(
        StageRole,
        TranslationKey,
        &SpirvShader,
        &LoopCapProvenance,
        &VerifiedProvenance,
    )> = Vec::new();
    for &(role, tkey) in &key.stages {
        match translated.get(&tkey) {
            Some(Ok(t)) => stages.push((role, tkey, &t.shader, &t.loop_caps, &t.provenance)),
            Some(Err(StageFailure::Hard(msg))) => return Err(StageFailure::Hard(msg.clone())),
            Some(Err(StageFailure::Unsupported(msg))) => {
                unsupported.get_or_insert_with(|| msg.clone());
            }
            None => {
                return Err(StageFailure::Hard(format!(
                    "no translation recorded for {:016x}",
                    tkey.shader_hash
                )));
            }
        }
    }
    if let Some(msg) = unsupported {
        return Err(StageFailure::Unsupported(msg));
    }
    for &(role, tkey, shader, _, _) in &stages {
        if hw_stage_of(role) != Some(shader.stage) {
            return Err(StageFailure::Hard(format!(
                "{:016x} translated as {:?}, expected {role:?}",
                tkey.shader_hash, shader.stage
            )));
        }
        check_compute_derivatives(&shader.spirv, profile)?;
    }

    let producer = stages
        .iter()
        .find(|s| matches!(s.0, StageRole::Vertex | StageRole::Mesh));
    let pixel = stages.iter().find(|s| s.0 == StageRole::Pixel);
    let mut final_words: BTreeMap<StageRole, Vec<u32>> = stages
        .iter()
        .map(|&(role, _, s, _, _)| (role, s.spirv.clone()))
        .collect();
    if let (Some(&(prod_role, _, prod, _, _)), Some(&(_, _, ps, _, _))) = (producer, pixel) {
        let linked = link_pixel(prod, ps, prod_role == StageRole::Mesh)?;
        final_words.insert(StageRole::Pixel, linked);
    }

    let rect_list_gs_words = if key.rect_list_gs {
        let Some(&(StageRole::Vertex, _, vs, _, _)) = producer else {
            return Err(StageFailure::Hard(
                "rectangle-list geometry stage requested without a vertex stage".into(),
            ));
        };
        let words = vesuvite_shader::emit_spirv::rect_list_gs_for_spirv(vs, pixel.map(|p| p.2))
            .map_err(|e| {
                StageFailure::Unsupported(format!("rectangle-list geometry stage: {e}"))
            })?;
        vesuvite_shader::spirv_val::validate_words(&words, SPIRV_VAL_ENV).map_err(|e| {
            StageFailure::Hard(format!("rectangle-list geometry stage spirv-val: {e}"))
        })?;
        Some(words)
    } else {
        None
    };

    let mut stage_waves = BTreeMap::new();
    let mut modules = Vec::with_capacity(stages.len());
    for &(role, tkey, shader, loop_caps, provenance) in &stages {
        let words = final_words.remove(&role).unwrap_or_default();
        let workgroup = reflect_workgroup_size(&words).map_err(StageFailure::Hard)?;
        let wave = resolve_stage_wave(profile, role, shader.required_subgroup_size, workgroup)
            .map_err(|e| StageFailure::Hard(format!("{:016x}: {e}", tkey.shader_hash)))?;
        stage_waves.insert(role, wave);
        let dxbc = shaders.get(tkey.shader_hash).ok_or_else(|| {
            StageFailure::Hard(format!("shader {:016x} left the catalog", tkey.shader_hash))
        })?;
        let layout = ReplayHeapLayout {
            title_limit: tkey.title_limit,
            view_null: tkey.view_null,
            has_resource_heap: false,
        };
        let requirements = extract_stage_requirements(
            role,
            tkey.shader_hash,
            dxbc,
            shader,
            loop_caps,
            provenance,
            &words,
            layout.loop_report_slot(),
        )
        .map_err(|e| StageFailure::Hard(format!("{:016x}: {e}", tkey.shader_hash)))?;
        modules.push(TranslatedStageModule {
            role,
            shader_hash: tkey.shader_hash,
            spirv_words: words,
            static_samplers: shader.static_samplers.clone(),
            required_subgroup_size: shader.required_subgroup_size,
            requirements,
        });
    }
    if rect_list_gs_words.is_some() {
        let wave = generated_geometry_wave(profile).map_err(StageFailure::Hard)?;
        stage_waves.insert(StageRole::Geometry, wave);
    }
    Ok(TranslatedStageSet {
        stages: modules,
        rect_list_gs_words,
        stage_waves,
    })
}

pub(super) fn link_pixel(
    producer: &SpirvShader,
    ps: &SpirvShader,
    mesh: bool,
) -> Result<Vec<u32>, StageFailure> {
    let mut outputs = producer.output_semantics.clone();
    outputs.extend(producer.prim_output_semantics.iter().cloned());
    let linked = vesuvite_shader::emit_spirv::link_stage_io(
        &producer.spirv,
        &outputs,
        &ps.spirv,
        &ps.input_semantics,
    )
    .map_err(|e| StageFailure::Hard(format!("link_stage_io: {e}")))?
    .unwrap_or_else(|| ps.spirv.clone());
    vesuvite_shader::spirv_val::validate_words(&linked, SPIRV_VAL_ENV)
        .map_err(|e| StageFailure::Hard(format!("linked pixel stage spirv-val: {e}")))?;
    check_stage_interface(&producer.spirv, &linked, mesh).map_err(StageFailure::Hard)?;
    Ok(linked)
}

pub(super) fn check_compute_derivatives(
    words: &[u32],
    profile: &TargetDeviceProfile,
) -> Result<(), StageFailure> {
    let need = crate::gpu::spirv_compute_derivatives(words).map_err(StageFailure::Hard)?;
    let any_ext = profile.compute_derivatives_khr || profile.compute_derivatives_nv;
    let mut missing = Vec::new();
    if need.ext_khr && !profile.compute_derivatives_khr {
        missing.push("SPV_KHR_compute_shader_derivatives");
    }
    if need.ext_nv && !profile.compute_derivatives_nv {
        missing.push("SPV_NV_compute_shader_derivatives");
    }
    if (need.quads || need.linear) && !any_ext {
        missing.push("compute derivative groups");
    }
    if need.quads && !profile.compute_derivative_quads {
        missing.push("computeDerivativeGroupQuads");
    }
    if need.linear && !profile.compute_derivative_linear {
        missing.push("computeDerivativeGroupLinear");
    }
    if missing.is_empty() {
        Ok(())
    } else {
        Err(StageFailure::Unsupported(format!(
            "{} lacks {}",
            profile.target,
            missing.join(" + ")
        )))
    }
}

pub fn subgroup_caps(profile: &TargetDeviceProfile) -> SubgroupSizeControlCaps {
    SubgroupSizeControlCaps {
        subgroup_size_control: !profile.required_subgroup_size_stages.is_empty(),
        compute_full_subgroups: profile.compute_full_subgroups,
        min_subgroup_size: profile.min_subgroup_size,
        max_subgroup_size: profile.max_subgroup_size,
        max_compute_workgroup_subgroups: profile.max_compute_workgroup_subgroups,
        required_subgroup_size_stages: profile.required_subgroup_size_stages,
    }
}

pub fn resolve_stage_wave(
    profile: &TargetDeviceProfile,
    role: StageRole,
    shader_required: Option<u32>,
    workgroup: Option<[u32; 3]>,
) -> Result<StageWaveEvidence, String> {
    let shader_required = shader_required.filter(|&s| s > 0);
    let target = profile.target;
    let host_wave = target.expected_wave();
    let (min_wave, max_wave) = (profile.min_subgroup_size, profile.max_subgroup_size);
    if min_wave == max_wave {
        if host_wave != min_wave || shader_required.is_some_and(|r| r != min_wave) {
            return Err(format!(
                "{role:?} on {target}: fixed wave{min_wave} hardware cannot run host wave{host_wave} / shader-required {shader_required:?}"
            ));
        }
        return Ok(StageWaveEvidence::FixedHardware { wave: min_wave });
    }
    let stage = role.vk_stage();
    if !profile.required_subgroup_size_stages.contains(stage) {
        if let Some(req) = shader_required {
            return Err(format!(
                "{role:?} on {target}: shader requires wave{req} but the stage is not in requiredSubgroupSizeStages {:?}",
                profile.required_subgroup_size_stages
            ));
        }
        return match role {
            StageRole::Vertex | StageRole::Geometry => {
                Ok(StageWaveEvidence::Unpinned { min_wave, max_wave })
            }
            StageRole::Compute | StageRole::Mesh | StageRole::Pixel => Err(format!(
                "{role:?} on {target}: wave{min_wave}..{max_wave} hardware cannot pin the stage (requiredSubgroupSizeStages {:?})",
                profile.required_subgroup_size_stages
            )),
        };
    }
    let desired = shader_required.unwrap_or(host_wave);
    if desired > host_wave {
        return Err(format!(
            "{role:?} on {target}: shader requires wave{desired}, wider than host wave{host_wave}"
        ));
    }
    let workgroup_stage =
        stage.intersects(vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::MESH_EXT);
    let requested_full = workgroup_stage
        && shader_required.is_some_and(|s| workgroup.is_some_and(|[x, _, _]| x > 0 && x % s == 0));
    let caps = subgroup_caps(profile);
    let plan = caps.resolve_stage(stage, Some(desired), workgroup, requested_full);
    if plan.required_subgroup_size != Some(desired) {
        return Err(format!(
            "{role:?} on {target}: cannot pin wave{desired} (workgroup {workgroup:?}) with {caps:?}"
        ));
    }
    if requested_full && !plan.require_full_subgroups {
        return Err(format!(
            "{role:?} on {target}: REQUIRE_FULL_SUBGROUPS is not supported by {caps:?}"
        ));
    }
    Ok(StageWaveEvidence::Pinned {
        wave: desired,
        full_subgroups: plan.require_full_subgroups,
    })
}

pub fn generated_geometry_wave(profile: &TargetDeviceProfile) -> Result<StageWaveEvidence, String> {
    resolve_stage_wave(profile, StageRole::Geometry, None, None)
}

pub fn native_program_for(dxbc: &[u8], role: StageRole) -> Result<NativeProgram, String> {
    let container = Container::parse(dxbc).map_err(|e| format!("container: {e}"))?;
    let dxil = container.part(FourCC::DXIL).ok_or("no DXIL part")?;
    let want = hw_stage_of(role).ok_or_else(|| format!("{role:?} has no native program"))?;
    vesuvite_shader::native_programs(dxil.data)
        .map_err(|e| format!("native programs: {e}"))?
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms
            )
        })
        .filter(|p| p.stage == want)
        .ok_or_else(|| format!("no {want:?} native program"))
}

pub fn native_layout_indices(native: &NativeProgram) -> (BTreeMap<(u8, u8, u32), u32>, u32) {
    let user_first = if native.is_spilled() {
        16
    } else {
        0
    };
    let mut out = BTreeMap::new();
    for rp in &native.layout {
        let tag = match rp.root {
            RootType::Constants => 0u8,
            RootType::Table => 1u8,
            _ => continue,
        };
        for d in 0..rp.sgprs {
            let idx = (u32::from(rp.user_data) + d).saturating_sub(user_first);
            out.insert((tag, rp.slot, d), idx);
        }
    }
    let base = native
        .layout
        .iter()
        .map(|rp| u32::from(rp.user_data) + rp.sgprs)
        .max()
        .unwrap_or(0)
        .saturating_sub(user_first);
    (out, base)
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SamplerProvenanceSummary {
    pub required_sampler_table_slots: BTreeSet<(u8, u32)>,
    pub sampler_table_root_slots: BTreeSet<u8>,
    pub sampler_heap_const_slots: BTreeSet<u32>,
    pub sampler_heap_dynamic: bool,
}

pub fn classify_table_resources(
    resources: &[UsedResource],
) -> (BTreeSet<(u8, u32)>, BTreeMap<(u8, u32), u32>, BTreeSet<(u8, u32)>) {
    let mut required_table_slots = BTreeSet::new();
    let mut structured_strides = BTreeMap::new();
    let mut raw_buffer_table_slots = BTreeSet::new();
    for u in resources {
        if u.root != RootType::Table || u.kind == ResourceType::Sampler {
            continue;
        }
        let entry = u.table_offset_dwords / 8;
        required_table_slots.insert((u.slot, entry));
        if matches!(u.kind, ResourceType::Srv | ResourceType::Uav) {
            if u.stride == 1 {
                raw_buffer_table_slots.insert((u.slot, entry));
            } else if u.stride > 1 {
                structured_strides.insert((u.slot, entry), u.stride);
            }
        }
    }
    (required_table_slots, structured_strides, raw_buffer_table_slots)
}

pub fn sampler_provenance_from_verified(
    provenance: &VerifiedProvenance,
    resources: &[UsedResource],
    set0_accesses: &[Set0Access],
) -> SamplerProvenanceSummary {
    let mut out = SamplerProvenanceSummary::default();
    for u in resources {
        if u.root == RootType::Table && u.kind == ResourceType::Sampler {
            let entry = u.table_offset_dwords / 4;
            out.required_sampler_table_slots.insert((u.slot, entry));
            out.sampler_table_root_slots.insert(u.slot);
        }
    }
    for a in set0_accesses {
        if a.binding == BIND_SAMPLER_HEAP
            && let ProvenSlot::Table {
                root_slot,
                table_slot,
            } = a.slot
        {
            out.required_sampler_table_slots.insert((root_slot, table_slot));
            out.sampler_table_root_slots.insert(root_slot);
        }
    }
    if let Some(accesses) = &provenance.accesses {
        for ap in accesses {
            if ap.kind != DescKind::Sampler {
                continue;
            }
            let set0_arms: Vec<ProvenanceArm> = ap
                .arms
                .iter()
                .copied()
                .filter(|arm| !matches!(arm, ProvenanceArm::ImmediateSampler))
                .collect();
            if !ap.arms.is_empty() && set0_arms.is_empty() && ap.bounds_verified {
                continue;
            }
            if !ap.bounds_verified || set0_arms.is_empty() {
                out.sampler_heap_dynamic = true;
            }
            for arm in set0_arms {
                match arm {
                    ProvenanceArm::Table { slot, entry } => {
                        out.required_sampler_table_slots.insert((slot, entry));
                        out.sampler_table_root_slots.insert(slot);
                    }
                    ProvenanceArm::Heap { entry } => {
                        out.sampler_heap_const_slots.insert(entry);
                    }
                    ProvenanceArm::HeapDynamic
                    | ProvenanceArm::TableDynamic { .. }
                    | ProvenanceArm::Root { .. }
                    | ProvenanceArm::Direct(_)
                    | ProvenanceArm::ImmediateSampler => {
                        out.sampler_heap_dynamic = true;
                    }
                }
            }
        }
    }
    out
}

pub fn unused_native_layout_dwords(
    native_layout_indices: &BTreeMap<(u8, u8, u32), u32>,
    user_data: &[vesuvite_shader::emit::UserData],
    user_data_dwords: u32,
) -> BTreeSet<u32> {
    let used: BTreeSet<u32> = user_data.iter().map(|u| u.index).collect();
    native_layout_indices
        .values()
        .copied()
        .filter(|&idx| idx < user_data_dwords && !used.contains(&idx))
        .collect()
}

pub fn extract_stage_requirements(
    role: StageRole,
    shader_hash: u64,
    dxbc: &[u8],
    spv: &SpirvShader,
    loop_caps: &LoopCapProvenance,
    provenance: &VerifiedProvenance,
    final_words: &[u32],
    loop_report_slot: u32,
) -> Result<TranslatedStageRequirements, String> {
    let native = native_program_for(dxbc, role)?;
    if native.stage != spv.stage {
        return Err(format!(
            "native {:?} != translated {:?}",
            native.stage, spv.stage
        ));
    }
    let (native_layout_indices, host_word_base) = native_layout_indices(&native);
    let metadata = reflect_spirv_metadata(final_words, role)?;
    let resources: Vec<UsedResource> = native.resources().copied().collect();
    let set0_accesses =
        set0_accesses_from_provenance(provenance, &resources, &metadata.images, loop_report_slot)?;
    let (verified_loop_cap_guards, has_loop_backedge, loop_report_store_emitted) =
        loop_cap_evidence_from_provenance(provenance)?;

    let (mut required_table_slots, structured_strides, raw_buffer_table_slots) =
        classify_table_resources(&resources);
    let of_records = spv
        .push_plan
        .as_ref()
        .map(|plan| super::records::requirements::asked(plan, final_words, &native_layout_indices, host_word_base, &resources, provenance))
        .transpose()?;
    let user_data = of_records.as_ref().map_or_else(|| spv.user_data.clone(), |r| r.user_data.clone());
    let user_data_dwords = user_data.iter().map(|u| u.index + 1).max().unwrap_or(0).next_multiple_of(4);
    required_table_slots.extend(of_records.iter().flat_map(|r| r.table_slots.iter().copied()));
    required_table_slots.extend(
        spv.half_views
            .iter()
            .map(|&(slot, dword)| (slot, dword / 8)),
    );
    for a in &set0_accesses {
        if let ProvenSlot::Table {
            root_slot,
            table_slot,
        } = a.slot
            && a.binding != BIND_SAMPLER_HEAP
        {
            required_table_slots.insert((root_slot, table_slot));
        }
    }
    let sampler_prov = sampler_provenance_from_verified(provenance, &resources, &set0_accesses);
    let unused_native_layout_dwords =
        unused_native_layout_dwords(&native_layout_indices, &user_data, if of_records.is_some() { host_word_base } else { user_data_dwords });
    let table_image_usages = table_image_usages(&set0_accesses);

    let dh = native.dynamic_heap();
    let dynamic_heap_unsafe = !dh.known
        || dh.read_buffer
        || dh.read_image
        || dh.uav_any
        || dh.dynamic_table_read
        || dh.dynamic_table_uav;
    // A records module has the host block where the lists have their globals.
    let no_globals = BTreeSet::new();
    let globals = if of_records.is_some() { &no_globals } else { &metadata.global_offsets };

    if let (Some(a), Some(b)) = (metadata.workgroup_size, spv.workgroup_size)
        && a != b
    {
        return Err(format!(
            "SPIR-V LocalSize {a:?} != translator workgroup {b:?}"
        ));
    }
    if let Some(info) = spv.mesh_info
        && (metadata.mesh_output_vertices != Some(info.max_vertices)
            || metadata.mesh_output_primitives != Some(info.max_primitives))
    {
        return Err(format!(
            "SPIR-V mesh outputs ({:?}, {:?}) != translator ({}, {})",
            metadata.mesh_output_vertices,
            metadata.mesh_output_primitives,
            info.max_vertices,
            info.max_primitives
        ));
    }

    let mut proven_set0_slots: Vec<(u32, ProvenSlot)> = set0_accesses
        .iter()
        .map(|a| (a.binding, a.slot))
        .collect();
    proven_set0_slots.sort();
    proven_set0_slots.dedup();
    let uses_dynamic_sampler_heap =
        metadata.uses_sampler_heap || set0_accesses.iter().any(|a| a.binding == BIND_SAMPLER_HEAP);
    let uses_rtas = metadata.uses_tlas
        || of_records.as_ref().is_some_and(|r| r.ray_structures)
        || set0_accesses.iter().any(|a| a.binding == BIND_TLAS)
        || globals.contains(&GLOBAL_OFF_RT_COUNTS);
    let uses_global_memory_or_pool = globals.contains(&GLOBAL_OFF_MEMORY)
        || globals.contains(&GLOBAL_OFF_POOL);
    let diff_heap_compat = compute_diff_heap_compat(
        provenance,
        &resources,
        &metadata.images,
        &set0_accesses,
        &required_table_slots,
        &user_data,
        &dh,
        uses_dynamic_sampler_heap,
        uses_rtas,
        uses_global_memory_or_pool,
    );
    let mut table_image_usages = table_image_usages;
    for a in &diff_heap_compat.multi_table_image_accesses {
        let ProvenSlot::Table { root_slot, table_slot } = a.slot else { continue };
        let entry = table_image_usages.entry((root_slot, table_slot)).or_default();
        if a.binding == BIND_SAMPLED_IMAGE {
            entry.sampled = true;
        } else if a.binding == BIND_STORAGE_IMAGE {
            entry.storage = true;
        }
    }

    Ok(TranslatedStageRequirements {
        stage: role,
        shader_hash,
        push_plan: spv.push_plan.clone(),
        user_data,
        user_data_dwords,
        uses_bda_user_data: false,
        uses_root_table: !spv.root_bindings.is_empty(),
        uses_globals_table: false,
        native_layout_indices,
        host_word_base,
        root_bindings: of_records.as_ref().map_or_else(|| spv.root_bindings.clone(), |r| r.root_bindings.clone()),
        required_table_slots,
        half_views: spv.half_views.iter().copied().collect(),
        required_sampler_table_slots: sampler_prov.required_sampler_table_slots,
        sampler_table_root_slots: sampler_prov.sampler_table_root_slots,
        sampler_heap_const_slots: sampler_prov.sampler_heap_const_slots,
        sampler_heap_dynamic: sampler_prov.sampler_heap_dynamic,
        unused_native_layout_dwords,
        raw_buffer_table_slots,
        structured_strides,
        set0_accesses,
        proven_set0_slots,
        reflected_images: metadata.images,
        table_image_usages,
        dynamic_heap_unsafe,
        diff_heap_compat,
        uses_dynamic_sampler_heap,
        uses_rtas,
        uses_global_memory_or_pool,
        uses_shifts_table: globals.contains(&GLOBAL_OFF_SHIFTS) || of_records.as_ref().is_some_and(|r| r.shifts),
        uses_strides_table: globals.contains(&GLOBAL_OFF_STRIDES) || of_records.as_ref().is_some_and(|r| r.strides),
        input_semantics: spv.input_semantics.clone(),
        output_semantics: spv.output_semantics.clone(),
        prim_output_semantics: spv.prim_output_semantics.clone(),
        required_subgroup_size: spv.required_subgroup_size,
        compute_workgroup_size: metadata.workgroup_size,
        shared_memory_bytes: metadata.shared_memory_bytes,
        mesh_output_vertices: metadata.mesh_output_vertices,
        mesh_output_primitives: metadata.mesh_output_primitives,
        loop_report_store_emitted,
        has_loop_backedge,
        verified_loop_cap_guards,
        loop_caps: loop_caps.clone(),
    })
}

pub fn table_image_usages(accesses: &[Set0Access]) -> BTreeMap<(u8, u32), ImageBindingUsage> {
    let mut out: BTreeMap<(u8, u32), ImageBindingUsage> = BTreeMap::new();
    for a in accesses {
        let ProvenSlot::Table {
            root_slot,
            table_slot,
        } = a.slot
        else {
            continue;
        };
        let usage = match a.binding {
            BIND_SAMPLED_IMAGE => ImageBindingUsage {
                sampled: true,
                storage: false,
            },
            BIND_STORAGE_IMAGE => ImageBindingUsage {
                sampled: false,
                storage: true,
            },
            _ => continue,
        };
        let entry = out.entry((root_slot, table_slot)).or_default();
        entry.sampled |= usage.sampled;
        entry.storage |= usage.storage;
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn compute_diff_heap_compat(
    provenance: &VerifiedProvenance,
    resources: &[UsedResource],
    reflected_images: &[ReflectedImageAccess],
    set0_accesses: &[Set0Access],
    required_table_slots: &BTreeSet<(u8, u32)>,
    user_data: &[vesuvite_shader::emit::UserData],
    dh: &vesuvite_shader::native_meta::FssmDynamicHeapAccess,
    uses_dynamic_sampler_heap: bool,
    uses_rtas: bool,
    uses_global_memory_or_pool: bool,
) -> DiffHeapCompat {
    let mut out = DiffHeapCompat::default();
    let mut disallowed = false;
    let mut writable_slots: BTreeSet<(u8, u32)> = BTreeSet::new();
    for u in resources {
        if u.root == RootType::Table && u.kind == ResourceType::Uav {
            writable_slots.insert((u.slot, u.table_offset_dwords / 8));
        }
    }
    for a in set0_accesses {
        if let ProvenSlot::Table { root_slot, table_slot } = a.slot
            && (a.stored || matches!(a.binding, BIND_STORAGE_IMAGE | BIND_STORAGE_TEXEL))
        {
            writable_slots.insert((root_slot, table_slot));
        }
    }
    if let Some(accesses) = &provenance.accesses {
        for ap in accesses {
            let stored = matches!(ap.role, AccessRole::Write | AccessRole::Atomic);
            let readonly = !stored && !ap.storage && matches!(ap.role, AccessRole::Read | AccessRole::Sample | AccessRole::Query);
            let set0_arms: Vec<ProvenanceArm> = match ap.kind {
                DescKind::Buffer => ap.arms.iter().copied().filter(|a| !matches!(a, ProvenanceArm::Root { .. })).collect(),
                DescKind::Sampler => ap.arms.iter().copied().filter(|a| !matches!(a, ProvenanceArm::ImmediateSampler)).collect(),
                _ => ap.arms.clone(),
            };
            if set0_arms.is_empty() && !ap.arms.is_empty() && ap.bounds_verified {
                continue;
            }
            if stored || ap.storage {
                for &arm in &set0_arms {
                    if let ProvenanceArm::Table { slot, entry } = arm {
                        writable_slots.insert((slot, entry));
                    }
                }
            }
            let slot = classify_provenance_slot(&set0_arms, ap.bounds_verified);
            if slot != ProvenSlot::DynamicOrUnknown {
                continue;
            }
            let (binding, image_meta) = match ap.kind {
                DescKind::Buffer => (BIND_STORAGE_BUFFER, None),
                DescKind::TypedBuffer => {
                    let b = if ap.storage { BIND_STORAGE_TEXEL } else { BIND_UNIFORM_TEXEL };
                    (b, Some(image_access_for(reflected_images, b, BIND_STORAGE_TEXEL, dim::BUFFER, false, false)))
                }
                DescKind::Image(shape) => {
                    let b = if ap.storage { BIND_STORAGE_IMAGE } else { BIND_SAMPLED_IMAGE };
                    (b, Some(image_access_for(reflected_images, b, BIND_STORAGE_IMAGE, image_dim_to_spv(shape.dim), shape.arrayed, shape.msaa)))
                }
                DescKind::Sampler | DescKind::Bvh => {
                    disallowed = true;
                    continue;
                }
            };
            if !ap.bounds_verified || set0_arms.is_empty() {
                disallowed = true;
                continue;
            }
            let mut tables: BTreeSet<(u8, u32)> = BTreeSet::new();
            let mut has_heap_dynamic = false;
            let mut bad_arm = false;
            for &arm in &set0_arms {
                match arm {
                    ProvenanceArm::Table { slot, entry } => {
                        tables.insert((slot, entry));
                    }
                    ProvenanceArm::HeapDynamic if readonly => {
                        has_heap_dynamic = true;
                    }
                    ProvenanceArm::Direct(c) if is_replay_null_slot(c) => {}
                    _ => {
                        bad_arm = true;
                        break;
                    }
                }
            }
            if bad_arm || (has_heap_dynamic && !readonly) {
                disallowed = true;
                continue;
            }
            if has_heap_dynamic {
                out.null_clamped_heap_reads += 1;
            }
            if tables.len() >= 2 || (has_heap_dynamic && !tables.is_empty()) {
                out.multi_table_selects += 1;
                for &(root_slot, table_slot) in &tables {
                    out.multi_table_slots.insert((root_slot, table_slot));
                    if let Some(img) = image_meta {
                        let access = Set0Access {
                            binding,
                            slot: ProvenSlot::Table { root_slot, table_slot },
                            image: Some(img),
                            stored,
                        };
                        if !out.multi_table_image_accesses.contains(&access) {
                            out.multi_table_image_accesses.push(access);
                        }
                    }
                }
            }
            out.allowed_diff_dynamic_bindings.insert(binding);
        }
    } else {
        disallowed = true;
    }
    let has_ud_res_heap = user_data.iter().any(|u| u.root == RootType::ResourceHeap);
    out.diff_only_allowed = dh.known
        && !dh.uav_any
        && !dh.dynamic_table_read
        && !dh.dynamic_table_uav
        && !uses_dynamic_sampler_heap
        && !uses_rtas
        && !uses_global_memory_or_pool
        && !has_ud_res_heap
        && !disallowed;
    out.readonly_table_slots = required_table_slots
        .union(&out.multi_table_slots)
        .copied()
        .filter(|s| !writable_slots.contains(s))
        .collect();
    out
}

fn is_replay_null_slot(slot: u32) -> bool {
    matches!(slot, REPLAY_NULL_SLOT | REPLAY_TITLE_NULL | REPLAY_VIEW_NULL)
}

fn classify_provenance_slot(arms: &[ProvenanceArm], bounds_verified: bool) -> ProvenSlot {
    if !bounds_verified || arms.is_empty() {
        return ProvenSlot::DynamicOrUnknown;
    }
    let mut tables: BTreeSet<(u8, u32)> = BTreeSet::new();
    let mut directs: BTreeSet<u32> = BTreeSet::new();
    for &arm in arms {
        match arm {
            ProvenanceArm::Table { slot, entry } => {
                tables.insert((slot, entry));
            }
            ProvenanceArm::Direct(c) => {
                directs.insert(c);
            }
            ProvenanceArm::TableDynamic { .. }
            | ProvenanceArm::Heap { .. }
            | ProvenanceArm::HeapDynamic
            | ProvenanceArm::Root { .. }
            | ProvenanceArm::ImmediateSampler => {
                return ProvenSlot::DynamicOrUnknown;
            }
        }
    }
    if tables.is_empty() {
        let &min = directs.first().expect("non-empty directs");
        let &max = directs.last().expect("non-empty directs");
        if min == max {
            ProvenSlot::ExactConst(min)
        } else {
            ProvenSlot::BoundedRange { min, max }
        }
    } else {
        let nulls_only = directs.iter().all(|&c| is_replay_null_slot(c));
        if tables.len() == 1 && nulls_only {
            let &(root_slot, table_slot) = tables.first().expect("one table");
            ProvenSlot::Table {
                root_slot,
                table_slot,
            }
        } else {
            ProvenSlot::DynamicOrUnknown
        }
    }
}

fn image_dim_to_spv(d: ImageDim) -> u32 {
    match d {
        ImageDim::D1 => dim::DIM_1D,
        ImageDim::D2 => dim::DIM_2D,
        ImageDim::D3 => dim::DIM_3D,
        ImageDim::Cube => dim::CUBE,
    }
}

fn image_access_for(
    reflected_images: &[ReflectedImageAccess],
    binding: u32,
    uav_binding: u32,
    spv_dim: u32,
    arrayed: bool,
    multisampled: bool,
) -> ReflectedImageAccess {
    reflected_images
        .iter()
        .copied()
        .find(|img| {
            img.binding == binding
                && img.dim == spv_dim
                && img.arrayed == arrayed
                && img.multisampled == multisampled
        })
        .unwrap_or(ReflectedImageAccess {
            binding,
            dim: spv_dim,
            arrayed,
            multisampled,
            sampled: if binding == uav_binding { 2 } else { 1 },
        })
}

pub fn set0_accesses_from_provenance(
    provenance: &VerifiedProvenance,
    _resources: &[UsedResource],
    reflected_images: &[ReflectedImageAccess],
    loop_report_slot: u32,
) -> Result<Vec<Set0Access>, String> {
    if !provenance.compiler_verified {
        return Err("v2 translation provenance is not compiler-verified".into());
    }
    let accesses = provenance
        .accesses
        .as_ref()
        .ok_or_else(|| "v2 translation provenance is missing verified descriptor accesses".to_string())?;
    if provenance.loop_cap_guards.is_none() {
        return Err("v2 translation provenance is missing verified loop-cap guards".into());
    }
    let mut out = Vec::new();
    let mut push_unique = |access: Set0Access| {
        if !out.contains(&access) {
            out.push(access);
        }
    };
    for ap in accesses {
        let stored = matches!(ap.role, AccessRole::Write | AccessRole::Atomic);
        match ap.kind {
            DescKind::Buffer => {
                let set0_arms: Vec<ProvenanceArm> = ap
                    .arms
                    .iter()
                    .copied()
                    .filter(|arm| !matches!(arm, ProvenanceArm::Root { .. }))
                    .collect();
                if !ap.arms.is_empty() && set0_arms.is_empty() && ap.bounds_verified {
                    continue;
                }
                push_unique(Set0Access {
                    binding: BIND_STORAGE_BUFFER,
                    slot: classify_provenance_slot(&set0_arms, ap.bounds_verified),
                    image: None,
                    stored,
                });
            }
            DescKind::TypedBuffer => {
                let slot = classify_provenance_slot(&ap.arms, ap.bounds_verified);
                let binding = if ap.storage {
                    BIND_STORAGE_TEXEL
                } else {
                    BIND_UNIFORM_TEXEL
                };
                let image = image_access_for(
                    reflected_images,
                    binding,
                    BIND_STORAGE_TEXEL,
                    dim::BUFFER,
                    false,
                    false,
                );
                push_unique(Set0Access {
                    binding,
                    slot,
                    image: Some(image),
                    stored,
                });
            }
            DescKind::Image(shape) => {
                let spv_dim = image_dim_to_spv(shape.dim);
                let slot = classify_provenance_slot(&ap.arms, ap.bounds_verified);
                let binding = if ap.storage {
                    BIND_STORAGE_IMAGE
                } else {
                    BIND_SAMPLED_IMAGE
                };
                let image = image_access_for(
                    reflected_images,
                    binding,
                    BIND_STORAGE_IMAGE,
                    spv_dim,
                    shape.arrayed,
                    shape.msaa,
                );
                push_unique(Set0Access {
                    binding,
                    slot,
                    image: Some(image),
                    stored,
                });
            }
            DescKind::Sampler => {
                let set0_arms: Vec<ProvenanceArm> = ap
                    .arms
                    .iter()
                    .copied()
                    .filter(|arm| !matches!(arm, ProvenanceArm::ImmediateSampler))
                    .collect();
                if !ap.arms.is_empty() && set0_arms.is_empty() && ap.bounds_verified {
                    continue;
                }
                push_unique(Set0Access {
                    binding: BIND_SAMPLER_HEAP,
                    slot: classify_provenance_slot(&set0_arms, ap.bounds_verified),
                    image: None,
                    stored: false,
                });
            }
            DescKind::Bvh => {
                push_unique(Set0Access {
                    binding: BIND_TLAS,
                    slot: classify_provenance_slot(&ap.arms, ap.bounds_verified),
                    image: None,
                    stored: false,
                });
            }
        }
    }
    if provenance.has_loop_report {
        push_unique(Set0Access {
            binding: BIND_STORAGE_BUFFER,
            slot: ProvenSlot::ExactConst(loop_report_slot),
            image: None,
            stored: true,
        });
    }
    Ok(out)
}

pub fn loop_cap_evidence_from_provenance(
    provenance: &VerifiedProvenance,
) -> Result<(BTreeSet<u32>, bool, bool), String> {
    if !provenance.compiler_verified {
        return Err("v2 translation provenance is not compiler-verified".into());
    }
    let guards = provenance
        .loop_cap_guards
        .as_ref()
        .ok_or_else(|| "v2 translation provenance is missing verified loop-cap guards".to_string())?;
    let verified_guard_limits: BTreeSet<u32> = guards.iter().map(|g| g.limit).collect();
    let has_loop_backedge = !verified_guard_limits.is_empty();
    let loop_report_store_emitted =
        provenance.has_loop_report && !guards.is_empty() && guards.iter().all(|g| g.has_report);
    Ok((
        verified_guard_limits,
        has_loop_backedge,
        loop_report_store_emitted,
    ))
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpirvMetadata {
    pub images: Vec<ReflectedImageAccess>,
    pub uses_sampler_heap: bool,
    pub uses_tlas: bool,
    pub global_offsets: BTreeSet<u32>,
    pub workgroup_size: Option<[u32; 3]>,
    pub shared_memory_bytes: u32,
    pub mesh_output_vertices: Option<u32>,
    pub mesh_output_primitives: Option<u32>,
}

pub fn reflect_spirv_metadata(words: &[u32], role: StageRole) -> Result<SpirvMetadata, String> {
    let m = SpvModule::parse(words)?;
    let mut out = SpirvMetadata::default();
    for (&var, &(ptr_ty, _)) in &m.vars {
        let Some((SET_BINDLESS, binding)) = m.set_binding(var) else {
            continue;
        };
        if binding == BIND_SAMPLER_HEAP {
            out.uses_sampler_heap = true;
        }
        if binding == BIND_TLAS {
            out.uses_tlas = true;
        }
        if let Some(img) = m.image_of_var(ptr_ty, binding)
            && !out.images.contains(&img)
        {
            out.images.push(img);
        }
    }
    for &id in m.defs.keys() {
        if let Some((PC_OFF_GLOBALS_BDA, off)) = m.bda_field(id) {
            out.global_offsets.insert(off & !15);
        }
    }
    out.workgroup_size = m.workgroup_size()?;
    out.shared_memory_bytes = m.shared_memory_bytes()?;
    for &(mode, operands, is_id) in &m.exec_modes {
        match (mode, is_id, operands) {
            (exec_mode::OUTPUT_VERTICES, false, [n, ..]) => out.mesh_output_vertices = Some(*n),
            (exec_mode::OUTPUT_PRIMITIVES_EXT, false, [n, ..]) => {
                out.mesh_output_primitives = Some(*n);
            }
            _ => {}
        }
    }
    if !matches!(role, StageRole::Mesh) {
        out.mesh_output_vertices = None;
        out.mesh_output_primitives = None;
    }
    Ok(out)
}

pub fn stage_loop_limit(role: StageRole) -> u32 {
    match emit::loop_limit() {
        emit::DEFAULT_LOOP_LIMIT => match role {
            StageRole::Pixel => 1 << 7,
            StageRole::Vertex | StageRole::Mesh | StageRole::Geometry => 1 << 8,
            StageRole::Compute => 1 << 12,
        },
        named => named,
    }
}

pub fn reflect_workgroup_size(words: &[u32]) -> Result<Option<[u32; 3]>, String> {
    SpvModule::parse(words)?.workgroup_size()
}

type Def<'w> = (u16, &'w [u32]);

pub struct SpvModule<'w> {
    defs: HashMap<u32, Def<'w>>,
    result_types: HashMap<u32, u32>,
    types: HashMap<u32, Def<'w>>,
    decorations: HashMap<u32, Vec<(u32, &'w [u32])>>,
    builtin_blocks: HashSet<u32>,
    vars: BTreeMap<u32, (u32, u32)>,
    pc_var: Option<u32>,
    exec_modes: Vec<(u32, &'w [u32], bool)>,
}

const TYPED_RESULT_OPS: [u16; 12] = [
    op::CONSTANT,
    op::LOAD,
    op::ACCESS_CHAIN,
    op::IN_BOUNDS_ACCESS_CHAIN,
    op::BITWISE_OR,
    op::I_ADD,
    op::SHIFT_LEFT_LOGICAL,
    op::BITCAST,
    op::U_CONVERT,
    op::CONVERT_U_TO_PTR,
    op::COMPOSITE_CONSTRUCT,
    op::VARIABLE,
];

impl<'w> SpvModule<'w> {
    pub fn parse(words: &'w [u32]) -> Result<Self, String> {
        if words.len() < 5 || words[0] != vesuvite_shader::emit_spirv::types::SPIRV_MAGIC {
            return Err("invalid SPIR-V header".into());
        }
        let mut m = SpvModule {
            defs: HashMap::new(),
            result_types: HashMap::new(),
            types: HashMap::new(),
            decorations: HashMap::new(),
            builtin_blocks: HashSet::new(),
            vars: BTreeMap::new(),
            pc_var: None,
            exec_modes: Vec::new(),
        };
        let mut at = 5;
        while at < words.len() {
            let head = words[at];
            let wc = (head >> 16) as usize;
            let opc = (head & 0xffff) as u16;
            if wc == 0 || at + wc > words.len() {
                return Err(format!("malformed SPIR-V instruction at word {at}"));
            }
            let o = &words[at + 1..at + wc];
            match opc {
                op::EXECUTION_MODE if o.len() >= 2 => m.exec_modes.push((o[1], &o[2..], false)),
                OP_EXECUTION_MODE_ID if o.len() >= 2 => m.exec_modes.push((o[1], &o[2..], true)),
                op::DECORATE if o.len() >= 2 => {
                    m.decorations.entry(o[0]).or_default().push((o[1], &o[2..]));
                }
                op::MEMBER_DECORATE if o.len() >= 3 && o[2] == dec::BUILTIN => {
                    m.builtin_blocks.insert(o[0]);
                }
                19..=39 | op::TYPE_ACCELERATION_STRUCTURE_KHR if !o.is_empty() => {
                    m.types.insert(o[0], (opc, &o[1..]));
                }
                _ => {}
            }
            if TYPED_RESULT_OPS.contains(&opc) && o.len() >= 2 {
                m.result_types.insert(o[1], o[0]);
                m.defs.insert(o[1], (opc, &o[2..]));
                if opc == op::VARIABLE && o.len() >= 3 {
                    m.vars.insert(o[1], (o[0], o[2]));
                    if o[2] == storage::PUSH_CONSTANT {
                        m.pc_var = Some(o[1]);
                    }
                }
            }
            at += wc;
        }
        Ok(m)
    }

    fn decoration(&self, id: u32, d: u32) -> Option<&'w [u32]> {
        self.decorations
            .get(&id)?
            .iter()
            .find(|(k, _)| *k == d)
            .map(|&(_, v)| v)
    }

    fn set_binding(&self, var: u32) -> Option<(u32, u32)> {
        let set = *self.decoration(var, dec::DESCRIPTOR_SET)?.first()?;
        let binding = *self.decoration(var, dec::BINDING)?.first()?;
        Some((set, binding))
    }

    fn int_type(&self, ty: u32) -> Option<(u32, bool)> {
        match self.types.get(&ty) {
            Some(&(op::TYPE_INT, [width, signed, ..])) => Some((*width, *signed != 0)),
            _ => None,
        }
    }

    fn scalar_width(&self, ty: u32) -> Option<u32> {
        match self.types.get(&ty) {
            Some(&(op::TYPE_INT | op::TYPE_FLOAT, [width, ..])) => Some(*width),
            _ => None,
        }
    }

    fn constant(&self, id: u32) -> Option<u64> {
        match self.defs.get(&id) {
            Some(&(op::CONSTANT, [lo])) => Some(u64::from(*lo)),
            Some(&(op::CONSTANT, [lo, hi])) => Some(u64::from(*lo) | (u64::from(*hi) << 32)),
            _ => None,
        }
    }

    fn int32_constant(&self, id: u32) -> Option<u32> {
        let ty = *self.result_types.get(&id)?;
        match (self.defs.get(&id), self.int_type(ty)) {
            (Some(&(op::CONSTANT, [v])), Some((32, _))) => Some(*v),
            _ => None,
        }
    }

    fn pointee(&self, ptr_ty: u32) -> Option<(u32, u32)> {
        match self.types.get(&ptr_ty) {
            Some(&(op::TYPE_POINTER, [storage, pointee])) => Some((*storage, *pointee)),
            _ => None,
        }
    }

    fn image_of_var(&self, ptr_ty: u32, binding: u32) -> Option<ReflectedImageAccess> {
        let (_, pointee) = self.pointee(ptr_ty)?;
        let elem = match *self.types.get(&pointee)? {
            (op::TYPE_RUNTIME_ARRAY, &[elem]) | (op::TYPE_ARRAY, &[elem, _]) => elem,
            _ => pointee,
        };
        let image = match self.types.get(&elem)? {
            &(op::TYPE_SAMPLED_IMAGE, [img]) => *img,
            _ => elem,
        };
        match self.types.get(&image)? {
            &(op::TYPE_IMAGE, [_, d, _, arrayed, ms, sampled, ..]) => Some(ReflectedImageAccess {
                binding,
                dim: *d,
                arrayed: *arrayed != 0,
                multisampled: *ms != 0,
                sampled: *sampled,
            }),
            _ => None,
        }
    }

    fn pc_dword(&self, id: u32) -> Option<u32> {
        let &(op::LOAD, [ptr, ..]) = self.defs.get(&id)? else {
            return None;
        };
        let &(op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN, [base, i0, i1]) =
            self.defs.get(ptr)?
        else {
            return None;
        };
        (Some(*base) == self.pc_var && self.constant(*i0) == Some(0)).then_some(())?;
        u32::try_from(self.constant(*i1)?).ok()
    }

    fn pc_u64(&self, id: u32) -> Option<u32> {
        let words = |lo: u32, hi: u32| -> Option<u32> {
            let d = self.pc_dword(lo)?;
            (self.pc_dword(hi) == Some(d + 1)).then_some(d * 4)
        };
        match *self.defs.get(&id)? {
            // v2 `push_u64`: `Bitcast(u64, uvec2(lo, hi))`.
            (op::BITCAST, &[v]) => {
                let &ty = self.result_types.get(&id)?;
                let &(op::COMPOSITE_CONSTRUCT, &[lo, hi]) = self.defs.get(&v)? else {
                    return None;
                };
                (self.int_type(ty) == Some((64, false))).then(|| words(lo, hi))?
            }
            (op::BITWISE_OR, &[x, y]) => {
                let pair = |lo: u32, hi: u32| -> Option<u32> {
                    let &(op::U_CONVERT, [lo_src]) = self.defs.get(&lo)? else {
                        return None;
                    };
                    let &(op::SHIFT_LEFT_LOGICAL, [hi_wide, by]) = self.defs.get(&hi)? else {
                        return None;
                    };
                    let &(op::U_CONVERT, [hi_src]) = self.defs.get(hi_wide)? else {
                        return None;
                    };
                    (self.constant(*by) == Some(32)).then(|| words(*lo_src, *hi_src))?
                };
                pair(x, y).or_else(|| pair(y, x))
            }
            _ => None,
        }
    }

    fn bda_field(&self, id: u32) -> Option<(u32, u32)> {
        let &(op::LOAD, [ptr, ..]) = self.defs.get(&id)? else {
            return None;
        };
        let &(op::CONVERT_U_TO_PTR, [addr]) = self.defs.get(ptr)? else {
            return None;
        };
        if let Some(base) = self.pc_u64(*addr) {
            return Some((base, 0));
        }
        let &(op::I_ADD, [a, b]) = self.defs.get(addr)? else {
            return None;
        };
        let split = |base: u32, off: u32| -> Option<(u32, u32)> {
            Some((self.pc_u64(base)?, u32::try_from(self.constant(off)?).ok()?))
        };
        split(*a, *b).or_else(|| split(*b, *a))
    }

    fn workgroup_size(&self) -> Result<Option<[u32; 3]>, String> {
        for &(mode, operands, is_id) in &self.exec_modes {
            match (mode, is_id, operands) {
                (exec_mode::LOCAL_SIZE, false, [x, y, z]) => return Ok(Some([*x, *y, *z])),
                (MODE_LOCAL_SIZE_ID, true, [x, y, z]) => {
                    let c = |id: u32| {
                        self.int32_constant(id)
                            .ok_or(format!("LocalSizeId operand {id} is not a constant"))
                    };
                    return Ok(Some([c(*x)?, c(*y)?, c(*z)?]));
                }
                _ => {}
            }
        }
        Ok(None)
    }

    fn type_bytes(&self, ty: u32, depth: u32) -> Result<u64, String> {
        if depth > 16 {
            return Err("workgroup type nesting too deep".into());
        }
        match self.types.get(&ty) {
            Some(&(op::TYPE_INT | op::TYPE_FLOAT, [width, ..])) => Ok(u64::from(*width / 8)),
            Some(&(op::TYPE_BOOL, _)) => Ok(4),
            Some(&(op::TYPE_VECTOR, [elem, count])) => {
                Ok(self.type_bytes(*elem, depth + 1)? * u64::from(*count))
            }
            Some(&(op::TYPE_ARRAY, [elem, len])) => {
                let n = self
                    .constant(*len)
                    .ok_or("workgroup array length is not a constant")?;
                Ok(self.type_bytes(*elem, depth + 1)? * n)
            }
            Some(&(op::TYPE_STRUCT, members)) => {
                members.iter().map(|&t| self.type_bytes(t, depth + 1)).sum()
            }
            other => Err(format!("workgroup variable of unsized type {other:?}")),
        }
    }

    fn shared_memory_bytes(&self) -> Result<u32, String> {
        let mut total = 0u64;
        for &(ptr_ty, storage_class) in self.vars.values() {
            if storage_class != storage::WORKGROUP {
                continue;
            }
            let (_, pointee) = self
                .pointee(ptr_ty)
                .ok_or("workgroup variable without a pointer type")?;
            total += self.type_bytes(pointee, 0)?;
        }
        u32::try_from(total).map_err(|_| format!("workgroup memory {total} bytes overflows u32"))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IoComponent {
    float: bool,
    width: u32,
    per_primitive: bool,
}

fn interface_components(
    words: &[u32],
    storage_class: u32,
    arrayed: bool,
) -> Result<BTreeMap<(u32, u32), IoComponent>, String> {
    let m = SpvModule::parse(words)?;
    let mut out = BTreeMap::new();
    for (&var, &(ptr_ty, class)) in &m.vars {
        if class != storage_class || m.decoration(var, dec::BUILTIN).is_some() {
            continue;
        }
        let (_, mut ty) = m
            .pointee(ptr_ty)
            .ok_or("interface variable without a pointer type")?;
        if m.builtin_blocks.contains(&ty) {
            continue;
        }
        let per_vertex =
            storage_class == storage::INPUT && m.decoration(var, dec::PER_VERTEX_KHR).is_some();
        if arrayed || per_vertex {
            match m.types.get(&ty) {
                Some(&(op::TYPE_ARRAY, [elem, _])) => ty = *elem,
                other => {
                    return Err(format!(
                        "arrayed interface variable {var} has type {other:?}"
                    ));
                }
            }
        }
        let (locations, elem) = match m.types.get(&ty) {
            Some(&(op::TYPE_ARRAY, [elem, len])) => {
                let n = m
                    .constant(*len)
                    .ok_or("interface array length is not a constant")?;
                (
                    u32::try_from(n).map_err(|_| "interface array too long")?,
                    *elem,
                )
            }
            _ => (1, ty),
        };
        let (scalar, comps) = match m.types.get(&elem) {
            Some(&(op::TYPE_VECTOR, [s, n])) => (*s, *n),
            Some(&(op::TYPE_INT | op::TYPE_FLOAT, _)) => (elem, 1),
            other => {
                return Err(format!(
                    "interface variable {var} has unsupported type {other:?}"
                ));
            }
        };
        let width = m
            .scalar_width(scalar)
            .ok_or("interface scalar without width")?;
        if width > 32 {
            return Err(format!(
                "interface variable {var} uses {width}-bit components"
            ));
        }
        let float = matches!(m.types.get(&scalar), Some(&(op::TYPE_FLOAT, _)));
        let location = *m
            .decoration(var, dec::LOCATION)
            .and_then(|v| v.first())
            .ok_or_else(|| format!("interface variable {var} has no Location"))?;
        let component = m
            .decoration(var, dec::COMPONENT)
            .and_then(|v| v.first().copied())
            .unwrap_or(0);
        let per_primitive = m.decoration(var, dec::PER_PRIMITIVE_EXT).is_some();
        if component + comps > 4 {
            return Err(format!("interface variable {var} overflows its location"));
        }
        for l in 0..locations {
            for c in component..component + comps {
                let slot = (location + l, c);
                let value = IoComponent {
                    float,
                    width,
                    per_primitive,
                };
                if out.insert(slot, value).is_some() {
                    return Err(format!("interface location {slot:?} declared twice"));
                }
            }
        }
    }
    Ok(out)
}

pub fn check_stage_interface(
    producer: &[u32],
    consumer: &[u32],
    mesh_producer: bool,
) -> Result<(), String> {
    let outputs = interface_components(producer, storage::OUTPUT, mesh_producer)?;
    let inputs = interface_components(consumer, storage::INPUT, false)?;
    for (slot, input) in &inputs {
        match outputs.get(slot) {
            Some(out) if out == input => {}
            Some(out) => {
                return Err(format!(
                    "pixel input at location {} component {} is {input:?} but the producer writes {out:?}",
                    slot.0, slot.1
                ));
            }
            None => {
                return Err(format!(
                    "pixel input at location {} component {} has no producer output",
                    slot.0, slot.1
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
pub mod fixtures {
    use super::*;
    use vesuvite_shader::emit_spirv::SubgroupPinStages;

    pub fn profile(target: TargetId) -> TargetDeviceProfile {
        let (min, max, stages, pin) = match target {
            TargetId::Rtx4090W32 => (32, 32, vk::ShaderStageFlags::ALL, SubgroupPinStages::ALL),
            TargetId::RadvW64 | TargetId::RadvW32 => (
                32,
                64,
                vk::ShaderStageFlags::COMPUTE
                    | vk::ShaderStageFlags::FRAGMENT
                    | vk::ShaderStageFlags::TASK_EXT
                    | vk::ShaderStageFlags::MESH_EXT,
                SubgroupPinStages::RADV_DEFAULT,
            ),
        };
        TargetDeviceProfile {
            target,
            device_name: target.as_str().into(),
            vendor_id: 0,
            device_id: 0,
            driver_version: 0,
            pipeline_cache_uuid: [0; 16],
            min_subgroup_size: min,
            max_subgroup_size: max,
            compute_full_subgroups: true,
            max_compute_workgroup_subgroups: 32,
            required_subgroup_size_stages: stages,
            pinnable_subgroup_stages: pin,
            maximal_reconvergence: true,
            quad_control: false,
            compute_derivatives_nv: false,
            compute_derivatives_khr: true,
            compute_derivative_quads: true,
            compute_derivative_linear: true,
            zero_init_workgroup_memory: true,
            pipeline_robustness_ssbo2: true,
            driver_floats: vesuvite_gpu_abi::DriverFloats::NONE,
            host_float: super::super::host_float::recorded_device_facts(target).process_options(),
            conservative_raster_supported: true,
            depth_bounds_supported: true,
            d24_s8_depth_attachment_supported: target == TargetId::Rtx4090W32,
            d24_s8_sampled_supported: target == TargetId::Rtx4090W32,
            d24_s8_storage_supported: false,
            max_compute_work_group_count: [65_535; 3],
            max_compute_work_group_size: [1024, 1024, 64],
            max_compute_work_group_invocations: 1024,
            max_compute_shared_memory_size: 65_536,
            max_mesh_work_group_count: [65_535; 3],
            max_mesh_work_group_size: [128, 128, 128],
            max_mesh_work_group_invocations: 128,
            max_mesh_shared_memory_size: 28_672,
            max_mesh_work_group_total_count: 1 << 22,
            max_mesh_output_vertices: 256,
            max_mesh_output_primitives: 256,
            max_push_constants_size: 256,
            max_draw_indirect_count: 1 << 30,
            max_color_attachments: 8,
            max_framebuffer_width: 16_384,
            max_framebuffer_height: 16_384,
            max_per_stage_sampled_images: 1 << 20,
            max_per_stage_storage_images: 1 << 20,
            max_per_stage_storage_buffers: 1 << 20,
            max_per_stage_samplers: 1 << 20,
            max_bound_descriptor_sets: 32,
            max_per_stage_resources: 1 << 22,
            max_descriptor_set_sampled_images: 1 << 20,
            max_descriptor_set_storage_images: 1 << 20,
            max_descriptor_set_storage_buffers: 1 << 20,
            max_descriptor_set_samplers: 1 << 20,
            format_support: BTreeMap::new(),
        }
    }

    pub struct SpvBuilder {
        pub words: Vec<u32>,
        next: u32,
    }

    impl SpvBuilder {
        pub fn new() -> Self {
            Self {
                words: vec![
                    vesuvite_shader::emit_spirv::types::SPIRV_MAGIC,
                    0x0001_0600,
                    0,
                    0,
                    0,
                ],
                next: 1,
            }
        }

        pub fn id(&mut self) -> u32 {
            let id = self.next;
            self.next += 1;
            id
        }

        pub fn inst(&mut self, opc: u16, operands: &[u32]) {
            self.words
                .push(((operands.len() as u32 + 1) << 16) | u32::from(opc));
            self.words.extend_from_slice(operands);
        }

        pub fn res(&mut self, opc: u16, ty: u32, operands: &[u32]) -> u32 {
            let id = self.id();
            let mut all = vec![ty, id];
            all.extend_from_slice(operands);
            self.inst(opc, &all);
            id
        }

        pub fn ty(&mut self, opc: u16, operands: &[u32]) -> u32 {
            let id = self.id();
            let mut all = vec![id];
            all.extend_from_slice(operands);
            self.inst(opc, &all);
            id
        }

        pub fn finish(mut self) -> Vec<u32> {
            self.words[3] = self.next;
            self.words
        }
    }
}

#[cfg(test)]
#[path = "../shader_math_oracle/asm.rs"]
mod oracle_asm;

#[cfg(test)]
#[allow(dead_code)]
#[path = "../shader_math_oracle/container.rs"]
mod oracle_container;

#[cfg(test)]
mod tests {
    use super::fixtures::{SpvBuilder, profile};
    use super::super::types::ExclusionReason;
    use super::*;
    use vesuvite_shader::RootType as Root;
    use vesuvite_shader::v2::ir::ImageShape;
    use vesuvite_shader::{AccessTexel, CompilerProvenance, LoopCap, LoopCapGuard};

    #[test]
    fn scope_guard_restores_prior_globals_even_on_panic() {
        let held = lock_translator();
        let original = TranslatorGlobals::current();
        let prior = TranslatorGlobals {
            title_limit: 77,
            heap_limit: 99,
        };
        prior.install();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _scope = TranslatorScopeGuard::enter(&held);
            assert_eq!(
                TranslatorGlobals::current(),
                TranslatorGlobals {
                    title_limit: REPLAY_TITLE_NULL,
                    heap_limit: REPLAY_VIEW_NULL,
                }
            );
            assert_eq!(TranslatorGlobals::current().title_limit + 2, REPLAY_LOOP_REPORT_SLOT);
            panic!("translator panicked");
        }));
        assert!(result.is_err());
        assert_eq!(TranslatorGlobals::current(), prior);
        {
            let _scope = TranslatorScopeGuard::enter(&held);
        }
        assert_eq!(TranslatorGlobals::current(), prior);
        original.install();
    }

    #[test]
    fn table_image_usages_mark_each_entry_by_binding() {
        let accesses = vec![
            Set0Access {
                binding: BIND_SAMPLED_IMAGE,
                slot: ProvenSlot::Table { root_slot: 7, table_slot: 2 },
                image: None,
                stored: false,
            },
            Set0Access {
                binding: BIND_STORAGE_IMAGE,
                slot: ProvenSlot::Table { root_slot: 7, table_slot: 3 },
                image: None,
                stored: true,
            },
            Set0Access {
                binding: BIND_SAMPLED_IMAGE,
                slot: ProvenSlot::Table { root_slot: 7, table_slot: 3 },
                image: None,
                stored: false,
            },
            Set0Access {
                binding: BIND_STORAGE_BUFFER,
                slot: ProvenSlot::Table { root_slot: 7, table_slot: 4 },
                image: None,
                stored: false,
            },
        ];
        let usages = table_image_usages(&accesses);
        assert_eq!(
            usages,
            BTreeMap::from([
                ((7, 2), ImageBindingUsage { sampled: true, storage: false }),
                ((7, 3), ImageBindingUsage { sampled: true, storage: true }),
            ])
        );
    }

    #[test]
    fn interface_check_requires_matching_producer_components() {
        let io = |storage_class: u32, location: u32, float: bool, comps: u32| {
            let mut b = SpvBuilder::new();
            let scalar = if float {
                b.ty(op::TYPE_FLOAT, &[32])
            } else {
                b.ty(op::TYPE_INT, &[32, 0])
            };
            let ty = if comps == 1 {
                scalar
            } else {
                b.ty(op::TYPE_VECTOR, &[scalar, comps])
            };
            let ptr = b.ty(op::TYPE_POINTER, &[storage_class, ty]);
            let var = b.res(op::VARIABLE, ptr, &[storage_class]);
            b.inst(op::DECORATE, &[var, dec::LOCATION, location]);
            b.finish()
        };
        let vs = io(storage::OUTPUT, 1, true, 4);
        assert!(check_stage_interface(&vs, &io(storage::INPUT, 1, true, 2), false).is_ok());
        assert!(check_stage_interface(&vs, &io(storage::INPUT, 2, true, 2), false).is_err());
        assert!(check_stage_interface(&vs, &io(storage::INPUT, 1, false, 2), false).is_err());
    }

    #[test]
    fn per_vertex_khr_input_strips_its_outer_array_for_location_assignment() {
        #[derive(Clone, Copy, PartialEq)]
        enum Vv {
            Plain,
            Array,
            PerVertex,
        }
        let module = |vec3s: &[(u32, u32, Vv)], uints: &[(u32, u32)]| {
            let mut b = SpvBuilder::new();
            let f32_ty = b.ty(op::TYPE_FLOAT, &[32]);
            let u32_ty = b.ty(op::TYPE_INT, &[32, 0]);
            let v3 = b.ty(op::TYPE_VECTOR, &[f32_ty, 3]);
            let three = b.res(op::CONSTANT, u32_ty, &[3]);
            let v3_arr = b.ty(op::TYPE_ARRAY, &[v3, three]);
            for &(class, location, per_vertex) in vec3s {
                let ty = if per_vertex == Vv::Plain { v3 } else { v3_arr };
                let ptr = b.ty(op::TYPE_POINTER, &[class, ty]);
                let var = b.res(op::VARIABLE, ptr, &[class]);
                b.inst(op::DECORATE, &[var, dec::LOCATION, location]);
                if per_vertex == Vv::PerVertex {
                    b.inst(op::DECORATE, &[var, dec::PER_VERTEX_KHR]);
                }
            }
            for &(class, location) in uints {
                let ptr = b.ty(op::TYPE_POINTER, &[class, u32_ty]);
                let var = b.res(op::VARIABLE, ptr, &[class]);
                b.inst(op::DECORATE, &[var, dec::LOCATION, location]);
                if class == storage::INPUT {
                    b.inst(op::DECORATE, &[var, dec::FLAT]);
                }
            }
            b.finish()
        };
        let producer = module(&[(storage::OUTPUT, 1, Vv::Plain)], &[(storage::OUTPUT, 2)]);
        let consumer = module(&[(storage::INPUT, 1, Vv::PerVertex)], &[(storage::INPUT, 2)]);
        let inputs = interface_components(&consumer, storage::INPUT, false).expect("per-vertex input");
        let slots: Vec<(u32, u32)> = inputs.keys().copied().collect();
        assert_eq!(slots, [(1, 0), (1, 1), (1, 2), (2, 0)]);
        assert_eq!(check_stage_interface(&producer, &consumer, false), Ok(()));

        let duplicate = module(&[(storage::INPUT, 1, Vv::PerVertex)], &[(storage::INPUT, 2), (storage::INPUT, 2)]);
        let err = interface_components(&duplicate, storage::INPUT, false).unwrap_err();
        assert!(err.contains("(2, 0) declared twice"), "{err}");

        let unstripped = module(&[(storage::INPUT, 1, Vv::Plain)], &[(storage::INPUT, 2)]);
        assert!(interface_components(&unstripped, storage::INPUT, false).is_ok());
        let undecorated = module(&[(storage::INPUT, 1, Vv::Array)], &[(storage::INPUT, 2)]);
        let err = interface_components(&undecorated, storage::INPUT, false).unwrap_err();
        assert!(err.contains("(2, 0) declared twice"), "{err}");
    }

    fn loop_kernel() -> Vec<u8> {
        loop_kernel_bounded_by(0)
    }

    fn counted_loop_kernel() -> Vec<u8> {
        loop_kernel_bounded_by(oracle_asm::int(4))
    }

    fn loop_kernel_bounded_by(bound: u32) -> Vec<u8> {
        use oracle_asm::{op::*, *};
        let mut a = Asm::new();
        a.push(sop1(S_MOV_B32, 20, int(0)));
        let top = a.here();
        a.push(sop2(S_ADD_U32, 20, 20, int(1)));
        a.push(sopc(S_CMP_LT_U32, 20, bound));
        a.branch(S_CBRANCH_SCC1, top);
        a.push(vop1(V_MOV_B32, 1, 20));
        a.push(vop1(V_MOV_B32, 2, int(0)));
        a.push2(global(
            GLOBAL_STORE_DWORD,
            1,
            2,
            oracle_container::UAV_SGPR,
            0,
        ));
        oracle_container::container(&a.finish(), 64, 0)
    }

    fn catalog_of(blobs: &[&[u8]]) -> ShaderCatalog {
        let mut bytes = super::super::catalog::SHADERS_TAG.to_vec();
        for blob in blobs {
            bytes.extend_from_slice(&(blob.len() as u32).to_le_bytes());
            bytes.extend_from_slice(blob);
        }
        ShaderCatalog::from_bytes(bytes).unwrap()
    }

    #[test]
    fn loop_kernel_translates_wave_locked_and_reports_the_exact_loop_slot() {
        let container = loop_kernel();
        let hash = super::super::catalog::blake3_shader_hash(&container);
        let catalog = catalog_of(&[&container]);
        let case_id = CaseId("cap0:cs.loop#0".into());
        let candidate = Stage1Candidate {
            case_id: case_id.clone(),
            capture_index: 0,
            capture_tag: "cap0".into(),
            capture_sample_ordinal: 0,
            pipeline_id: 1,
            stage_combo: StageCombo::Compute,
            dispatch_kind: 1,
            stage_hashes: vec![(StageRole::Compute, hash)],
            quad_mask_needed: false,
            dual_src_blend: false,
            rect_list_gs_needed: false,
            graphics_state: None,
            viewport_extent: None,
            heap_layout: ReplayHeapLayout::default(),
        };
        let profiles: BTreeMap<TargetId, TargetDeviceProfile> =
            [TargetId::Rtx4090W32, TargetId::RadvW64]
                .into_iter()
                .map(|t| (t, profile(t)))
                .collect();
        let before = {
            let _held = lock_translator();
            TranslatorGlobals::current()
        };
        let out = translate_stage1_batch(&[candidate], &catalog, &profiles);
        assert_eq!(out.len(), 2);
        let report = emit::loop_report();
        for target in [TargetId::Rtx4090W32, TargetId::RadvW64] {
            let TranslationOutcome::Ok(set) = &out[&(case_id.clone(), target)] else {
                panic!("{target}: {:?}", out[&(case_id.clone(), target)]);
            };
            let req = &set.stages[0].requirements;
            assert_eq!(req.compute_workgroup_size, Some([64, 1, 1]));
            assert_eq!(
                req.loop_report_store_emitted, report,
                "{target}: VSV_LOOP_REPORT={report}"
            );
            let exact = req.proven_set0_slots.contains(&(
                BIND_STORAGE_BUFFER,
                ProvenSlot::ExactConst(REPLAY_LOOP_REPORT_SLOT),
            ));
            assert_eq!(
                exact, report,
                "{target}: the loop report store indexes the exact constant slot 3"
            );
            assert!(
                req.user_data
                    .iter()
                    .any(|u| u.root == Root::Constants && u.slot == 0)
            );
            let wave = set.stage_waves[&StageRole::Compute];
            let shader_required = set.stages[0].required_subgroup_size;
            match target {
                TargetId::Rtx4090W32 => {
                    assert_eq!(wave, StageWaveEvidence::FixedHardware { wave: 32 })
                }
                _ => assert!(
                    matches!(
                        wave,
                        StageWaveEvidence::Pinned { wave, .. } if wave == shader_required.unwrap_or(64)
                    ),
                    "{target}: {wave:?} (shader requires {shader_required:?})"
                ),
            }
        }
        let _held = lock_translator();
        assert_eq!(
            TranslatorGlobals::current(),
            before,
            "the batch restores translator globals"
        );
    }

    fn table_store_kernel(entry: u32) -> Vec<u8> {
        use oracle_asm::{op::*, *};
        let mut a = Asm::new();
        a.v_mov_lit(1, 0x7ab1_e5ed);
        a.push(vop2(V_LSHLREV_B32, 2, int(2), 0));
        a.push(sop1(S_MOV_B32, 1, int(0)));
        a.push2(smem(2, 16, 0, (entry * 32) as i32, NULL)).wait();
        a.push2(mubuf(BUFFER_STORE_DWORD, 1, 2, 16, int(0), 0, true, false));
        oracle_container::table_container(&a.finish(), false)
    }

    #[test]
    fn translated_table_root_store_proves_the_table_slot() {
        let container = table_store_kernel(1);
        let hash = super::super::catalog::blake3_shader_hash(&container);
        let catalog = catalog_of(&[&container]);
        let case_id = CaseId("cap0:cs.table#0".into());
        let candidate = Stage1Candidate {
            case_id: case_id.clone(),
            capture_index: 0,
            capture_tag: "cap0".into(),
            capture_sample_ordinal: 0,
            pipeline_id: 1,
            stage_combo: StageCombo::Compute,
            dispatch_kind: 1,
            stage_hashes: vec![(StageRole::Compute, hash)],
            quad_mask_needed: false,
            dual_src_blend: false,
            rect_list_gs_needed: false,
            graphics_state: None,
            viewport_extent: None,
            heap_layout: ReplayHeapLayout::default(),
        };
        let targets = [TargetId::Rtx4090W32, TargetId::RadvW64];
        let profiles: BTreeMap<TargetId, TargetDeviceProfile> =
            targets.into_iter().map(|t| (t, profile(t))).collect();
        let out = translate_stage1_batch(&[candidate], &catalog, &profiles);
        for target in targets {
            let TranslationOutcome::Ok(set) = &out[&(case_id.clone(), target)] else {
                panic!("{target}: {:?}", out[&(case_id.clone(), target)]);
            };
            let req = &set.stages[0].requirements;
            let stores: Vec<ProvenSlot> = req
                .proven_set0_slots
                .iter()
                .filter(|&&(b, _)| b == BIND_STORAGE_BUFFER)
                .map(|&(_, s)| s)
                .filter(|&s| s != ProvenSlot::ExactConst(REPLAY_LOOP_REPORT_SLOT))
                .collect();
            assert_eq!(
                stores,
                vec![ProvenSlot::Table {
                    root_slot: 0,
                    table_slot: 1
                }],
                "{target}: {:?}",
                req.proven_set0_slots
            );
            assert!(req.required_table_slots.contains(&(0, 1)), "{target}");
        }
    }

    #[test]
    fn missing_catalog_shader_is_a_hard_failure_not_an_exclusion() {
        let catalog = catalog_of(&[]);
        let case_id = CaseId("cap0:cs.missing#0".into());
        let candidate = Stage1Candidate {
            case_id: case_id.clone(),
            capture_index: 0,
            capture_tag: "cap0".into(),
            capture_sample_ordinal: 0,
            pipeline_id: 1,
            stage_combo: StageCombo::Compute,
            dispatch_kind: 1,
            stage_hashes: vec![(StageRole::Compute, 0xdead)],
            quad_mask_needed: false,
            dual_src_blend: false,
            rect_list_gs_needed: false,
            graphics_state: None,
            viewport_extent: None,
            heap_layout: ReplayHeapLayout::default(),
        };
        let profiles = BTreeMap::from([(TargetId::RadvW32, profile(TargetId::RadvW32))]);
        let out = translate_stage1_batch(&[candidate], &catalog, &profiles);
        let outcome = &out[&(case_id, TargetId::RadvW32)];
        assert!(
            matches!(outcome, TranslationOutcome::HardFailure(_)),
            "{outcome:?}"
        );
        assert_eq!(outcome.exclusion(), None);
    }

    fn pinned(wave: u32, full_subgroups: bool) -> StageWaveEvidence {
        StageWaveEvidence::Pinned {
            wave,
            full_subgroups,
        }
    }

    const CS_WG: Option<[u32; 3]> = Some([64, 1, 1]);

    #[test]
    fn wave_independent_radv_stages_pin_the_target_host_wave() {
        for (target, wave) in [(TargetId::RadvW64, 64), (TargetId::RadvW32, 32)] {
            let radv = profile(target);
            assert_eq!(
                resolve_stage_wave(&radv, StageRole::Compute, None, CS_WG),
                Ok(pinned(wave, false)),
                "{target}"
            );
            assert_eq!(
                resolve_stage_wave(&radv, StageRole::Mesh, None, CS_WG),
                Ok(pinned(wave, false)),
                "{target}"
            );
            assert_eq!(
                resolve_stage_wave(&radv, StageRole::Pixel, None, None),
                Ok(pinned(wave, false)),
                "{target}"
            );
        }
    }

    #[test]
    fn native_wave32_radv_compute_pins_wave32_on_both_radv_targets() {
        for target in [TargetId::RadvW64, TargetId::RadvW32] {
            assert_eq!(
                resolve_stage_wave(&profile(target), StageRole::Compute, Some(32), CS_WG),
                Ok(pinned(32, true)),
                "{target}"
            );
        }
    }

    #[test]
    fn native_wave64_radv_compute_pins_on_w64_and_fails_closed_on_w32() {
        assert_eq!(
            resolve_stage_wave(&profile(TargetId::RadvW64), StageRole::Compute, Some(64), CS_WG),
            Ok(pinned(64, true))
        );
        let err =
            resolve_stage_wave(&profile(TargetId::RadvW32), StageRole::Compute, Some(64), CS_WG)
                .unwrap_err();
        assert!(err.contains("wider than host wave32"), "{err}");
        assert_eq!(
            resolve_stage_wave(&profile(TargetId::RadvW64), StageRole::Compute, Some(64), Some([96, 1, 1])),
            Ok(pinned(64, false))
        );
    }

    #[test]
    fn radv_pin_fails_closed_when_the_workgroup_cannot_fit_the_wave() {
        let radv = profile(TargetId::RadvW32);
        assert!(resolve_stage_wave(&radv, StageRole::Compute, None, Some([1024, 2, 1])).is_err());
        assert!(resolve_stage_wave(&radv, StageRole::Compute, None, None).is_err());
    }

    #[test]
    fn unpinnable_radv_stages_stay_unpinned_and_reject_shader_requirements() {
        for target in [TargetId::RadvW64, TargetId::RadvW32] {
            let radv = profile(target);
            for role in [StageRole::Vertex, StageRole::Geometry] {
                assert_eq!(
                    resolve_stage_wave(&radv, role, None, None),
                    Ok(StageWaveEvidence::Unpinned {
                        min_wave: 32,
                        max_wave: 64
                    }),
                    "{target} {role:?}"
                );
                assert!(resolve_stage_wave(&radv, role, Some(32), None).is_err());
            }
        }
    }

    #[test]
    fn fixed_width_hardware_reports_fixed_evidence_and_rejects_other_waves() {
        let rtx = profile(TargetId::Rtx4090W32);
        for (role, required, wg) in [
            (StageRole::Pixel, Some(32), None),
            (StageRole::Pixel, None, None),
            (StageRole::Vertex, None, None),
            (StageRole::Compute, None, CS_WG),
        ] {
            assert_eq!(
                resolve_stage_wave(&rtx, role, required, wg),
                Ok(StageWaveEvidence::FixedHardware { wave: 32 }),
                "{role:?}"
            );
        }
        assert!(resolve_stage_wave(&rtx, StageRole::Compute, Some(64), CS_WG).is_err());
        let mislabeled = TargetDeviceProfile {
            target: TargetId::RadvW64,
            ..rtx
        };
        assert!(resolve_stage_wave(&mislabeled, StageRole::Compute, None, CS_WG).is_err());
    }

    #[test]
    fn multi_width_hardware_fails_closed_for_unpinnable_compute_mesh_and_pixel() {
        for target in [TargetId::RadvW64, TargetId::RadvW32] {
            let radv = TargetDeviceProfile {
                required_subgroup_size_stages: vk::ShaderStageFlags::VERTEX,
                ..profile(target)
            };
            for (role, wg) in [
                (StageRole::Compute, CS_WG),
                (StageRole::Mesh, CS_WG),
                (StageRole::Pixel, None),
            ] {
                let err = resolve_stage_wave(&radv, role, None, wg).unwrap_err();
                assert!(err.contains("cannot pin the stage"), "{target} {role:?}: {err}");
            }
            assert_eq!(
                resolve_stage_wave(&radv, StageRole::Geometry, None, None),
                Ok(StageWaveEvidence::Unpinned { min_wave: 32, max_wave: 64 }),
                "{target}"
            );
            assert_eq!(
                resolve_stage_wave(&radv, StageRole::Vertex, None, None),
                Ok(pinned(target.expected_wave(), false)),
                "{target}"
            );
        }
    }

    #[test]
    fn generated_geometry_wave_follows_the_stage_pin_support() {
        assert_eq!(
            generated_geometry_wave(&profile(TargetId::Rtx4090W32)),
            Ok(StageWaveEvidence::FixedHardware { wave: 32 })
        );
        for target in [TargetId::RadvW64, TargetId::RadvW32] {
            let unpinnable = profile(target);
            assert_eq!(
                generated_geometry_wave(&unpinnable),
                Ok(StageWaveEvidence::Unpinned { min_wave: 32, max_wave: 64 }),
                "{target}"
            );
            let pinnable = TargetDeviceProfile {
                required_subgroup_size_stages: unpinnable.required_subgroup_size_stages
                    | vk::ShaderStageFlags::GEOMETRY,
                ..unpinnable
            };
            assert_eq!(
                generated_geometry_wave(&pinnable),
                Ok(pinned(target.expected_wave(), false)),
                "{target}"
            );
        }
    }

    fn table_copy_kernel(src: u32, dst: u32) -> Vec<u8> {
        use oracle_asm::{op::*, *};
        let mut a = Asm::new();
        a.push(vop2(V_LSHLREV_B32, 2, int(2), 0));
        a.push(sop1(S_MOV_B32, 1, int(0)));
        a.push2(smem(2, 16, 0, (src * 32) as i32, NULL)).wait();
        a.push2(mubuf_load(3, 2, 16, int(0), 0, true)).wait();
        a.push2(smem(2, 24, 0, (dst * 32) as i32, NULL)).wait();
        a.push2(mubuf(BUFFER_STORE_DWORD, 3, 2, 24, int(0), 0, true, false));
        oracle_container::table_container(&a.finish(), false)
    }

    #[test]
    fn translated_capped_loop_sets_the_loop_backedge_and_counted_or_straight_line_does_not() {
        let looped = loop_kernel();
        let counted = counted_loop_kernel();
        let straight = table_store_kernel(1);
        let catalog = catalog_of(&[&looped, &counted, &straight]);
        let profiles = BTreeMap::from([(TargetId::Rtx4090W32, profile(TargetId::Rtx4090W32))]);
        let mut candidates = Vec::new();
        for (tag, container) in [("loop", &looped), ("counted", &counted), ("straight", &straight)] {
            candidates.push(Stage1Candidate {
                case_id: CaseId(format!("cap0:cs.{tag}#0")),
                capture_index: 0,
                capture_tag: "cap0".into(),
                capture_sample_ordinal: 0,
                pipeline_id: 1,
                stage_combo: StageCombo::Compute,
                dispatch_kind: 1,
                stage_hashes: vec![(
                    StageRole::Compute,
                    super::super::catalog::blake3_shader_hash(container),
                )],
                quad_mask_needed: false,
                dual_src_blend: false,
                rect_list_gs_needed: false,
                graphics_state: None,
                viewport_extent: None,
                heap_layout: ReplayHeapLayout::default(),
            });
        }
        let out = translate_stage1_batch(&candidates, &catalog, &profiles);
        let report = emit::loop_report();
        for (tag, capped) in [("loop", true), ("counted", false), ("straight", false)] {
            let key = (CaseId(format!("cap0:cs.{tag}#0")), TargetId::Rtx4090W32);
            let TranslationOutcome::Ok(set) = &out[&key] else {
                panic!("{tag}: {:?}", out[&key]);
            };
            let req = &set.stages[0].requirements;
            assert_eq!(req.has_loop_backedge, capped, "{tag}");
            assert_eq!(req.loop_report_store_emitted, capped && report, "{tag}: VSV_LOOP_REPORT={report}");
        }
    }

    fn compute_candidate(tag: &str, container: &[u8]) -> Stage1Candidate {
        Stage1Candidate {
            case_id: CaseId(format!("cap0:cs.{tag}#0")),
            capture_index: 0,
            capture_tag: "cap0".into(),
            capture_sample_ordinal: 0,
            pipeline_id: 1,
            stage_combo: StageCombo::Compute,
            dispatch_kind: 1,
            stage_hashes: vec![(
                StageRole::Compute,
                super::super::catalog::blake3_shader_hash(container),
            )],
            quad_mask_needed: false,
            dual_src_blend: false,
            rect_list_gs_needed: false,
            graphics_state: None,
            viewport_extent: None,
            heap_layout: ReplayHeapLayout::default(),
        }
    }

    fn with_loop_caps(set: &TranslatedStageSet, loop_caps: LoopCapProvenance) -> TranslatedStageSet {
        let mut set = set.clone();
        set.stages[0].requirements.loop_caps = loop_caps;
        set
    }

    fn translate_computes(
        kernels: &[(&str, &[u8])],
        targets: &[TargetId],
    ) -> BTreeMap<(CaseId, TargetId), TranslationOutcome> {
        let blobs: Vec<&[u8]> = kernels.iter().map(|&(_, k)| k).collect();
        let candidates: Vec<Stage1Candidate> =
            kernels.iter().map(|&(tag, k)| compute_candidate(tag, k)).collect();
        let profiles: BTreeMap<TargetId, TargetDeviceProfile> =
            targets.iter().map(|&t| (t, profile(t))).collect();
        translate_stage1_batch(&candidates, &catalog_of(&blobs), &profiles)
    }

    fn valid_set<'o>(
        out: &'o BTreeMap<(CaseId, TargetId), TranslationOutcome>,
        tag: &str,
        target: TargetId,
    ) -> &'o TranslatedStageSet {
        let key = (CaseId(format!("cap0:cs.{tag}#0")), target);
        let TranslationOutcome::Ok(set) = &out[&key] else {
            panic!("{tag} on {target}: {:?}", out[&key]);
        };
        vesuvite_shader::spirv_val::validate_words(&set.stages[0].spirv_words, SPIRV_VAL_ENV)
            .unwrap_or_else(|e| panic!("{tag} on {target}: {e}"));
        set
    }

    fn emitted(limits: impl IntoIterator<Item = u32>) -> LoopCapProvenance {
        LoopCapProvenance::Emitted(
            limits.into_iter().map(|limit| vesuvite_shader::LoopCap { offset: 0, limit }).collect(),
        )
    }

    const LOOP_TARGETS: [TargetId; 2] = [TargetId::Rtx4090W32, TargetId::RadvW64];

    /// F344: v2's emitted caps match compiler-verified guards; a literal count keeps none.
    #[test]
    fn v2_emitted_loop_caps_match_the_verified_guards() {
        let (looped, counted) = (loop_kernel(), counted_loop_kernel());
        let out = translate_computes(&[("loop", &looped), ("counted", &counted)], &LOOP_TARGETS);
        let floor = stage_loop_limit(StageRole::Compute);
        let verify = |set: &TranslatedStageSet, tag: &str, target| {
            super::super::admit::verify_loop_cap_provenance(&CaseId(format!("cap0:cs.{tag}#0")), target, set)
        };
        for target in LOOP_TARGETS {
            let capped = valid_set(&out, "loop", target);
            let req = &capped.stages[0].requirements;
            let LoopCapProvenance::Emitted(caps) = &req.loop_caps else {
                panic!("{target}: v2 rows carry emitted provenance: {:?}", req.loop_caps);
            };
            assert_eq!(caps.iter().map(|c| c.limit).collect::<Vec<_>>(), [floor], "{target}");
            assert_eq!(req.verified_loop_cap_guards, BTreeSet::from([floor]), "{target}: verified guard limit matches");
            assert!(req.has_loop_backedge, "{target}");
            assert_eq!(verify(capped, "loop", target), Ok(()), "{target}");
            let unclaimed = with_loop_caps(capped, emitted([]));
            assert!(verify(&unclaimed, "loop", target).unwrap_err().contains("without emitted provenance"), "{target}");

            let uncapped = valid_set(&out, "counted", target);
            let req = &uncapped.stages[0].requirements;
            assert_eq!(req.loop_caps, emitted([]), "{target}: a literal count emits no cap");
            assert!(req.verified_loop_cap_guards.is_empty() && !req.has_loop_backedge, "{target}: {:?}", req.verified_loop_cap_guards);
            assert_eq!(verify(uncapped, "counted", target), Ok(()), "{target}");
            let claimed = with_loop_caps(uncapped, emitted([floor]));
            let err = verify(&claimed, "counted", target).unwrap_err();
            assert!(err.contains("no matching verified guard"), "{target}: {err}");
        }
    }

    #[test]
    fn v2_table_entry_helper_proves_the_table_slot() {
        let (copy, store) = (table_copy_kernel(1, 2), table_store_kernel(1));
        let targets = [TargetId::Rtx4090W32, TargetId::RadvW64, TargetId::RadvW32];
        let out = translate_computes(&[("copy", &copy), ("store", &store)], &targets);
        // The copy kernel is wave64-only: v2 refuses to split its ordered global memory across halves.
        let rows = [("copy", TargetId::RadvW64, vec![1, 2])]
            .into_iter()
            .chain(targets.map(|t| ("store", t, vec![1])));
        for (tag, target, entries) in rows {
            let set = valid_set(&out, tag, target);
            let req = &set.stages[0].requirements;
            let buffers: BTreeSet<ProvenSlot> = req
                .proven_set0_slots
                .iter()
                .filter(|&&(b, s)| b == BIND_STORAGE_BUFFER && s != ProvenSlot::ExactConst(REPLAY_LOOP_REPORT_SLOT))
                .map(|&(_, s)| s)
                .collect();
            let want: BTreeSet<ProvenSlot> =
                entries.iter().map(|&table_slot| ProvenSlot::Table { root_slot: 0, table_slot }).collect();
            assert_eq!(buffers, want, "{tag} on {target}: {:?}", req.proven_set0_slots);
            assert!(entries.iter().all(|&e| req.required_table_slots.contains(&(0, e))), "{tag} on {target}");
            assert!(!req.dynamic_heap_unsafe, "{tag} on {target}");
            assert!(req.table_image_usages.is_empty(), "{tag} on {target}");
        }
    }

    #[test]
    fn translation_key_carries_the_compiler_and_host_width_into_the_options() {
        let candidate = compute_candidate("loop", &loop_kernel());
        for (target, width) in [(TargetId::Rtx4090W32, Width::W32), (TargetId::RadvW64, Width::W64)] {
            let key = TranslationKey::for_stage(&candidate, StageRole::Compute, 1, &profile(target), true, FloatContract::Exact);
            let opts = key.options();
            assert_eq!((opts.compiler, opts.host_wave), (CompilerProvenance::V2, Some(width)), "{target}");
        }
    }

    fn quad_dpp_kernel() -> Vec<u8> {
        use oracle_asm::{op::*, *};
        let mut a = Asm::new();
        a.push(vop1(V_MOV_B32, 1, 0xfa));
        a.push(dpp_word(0, quad_ctrl([1, 0, 3, 2]), false, 0xf, 0xf));
        a.push(vop1(V_MOV_B32, 2, int(0)));
        a.push2(global(GLOBAL_STORE_DWORD, 1, 2, oracle_container::UAV_SGPR, 0));
        oracle_container::container(&a.finish(), 64, 0)
    }

    fn with_derivatives(target: TargetId, quads: bool, linear: bool) -> TargetDeviceProfile {
        TargetDeviceProfile { compute_derivative_quads: quads, compute_derivative_linear: linear, ..profile(target) }
    }

    #[test]
    fn translation_key_carries_the_compute_derivative_groups_into_the_options() {
        let candidate = compute_candidate("loop", &loop_kernel());
        let key = |p: &TargetDeviceProfile| TranslationKey::for_stage(&candidate, StageRole::Compute, 1, p, true, FloatContract::Exact);
        for (quads, linear) in [(false, false), (true, false), (false, true), (true, true)] {
            let k = key(&with_derivatives(TargetId::RadvW64, quads, linear));
            assert_eq!((k.compute_derivative_quads, k.compute_derivative_linear), (quads, linear));
            let o = k.options();
            assert_eq!((o.compute_derivative_group_quads, o.compute_derivative_group_linear), (quads, linear));
        }
        let nv_only = TargetDeviceProfile { compute_derivatives_khr: false, compute_derivatives_nv: true, ..profile(TargetId::Rtx4090W32) };
        let o = key(&nv_only).options();
        assert!(!o.compute_derivative_group_quads && !o.compute_derivative_group_linear, "v2 declares only the KHR extension");
        assert_ne!(key(&with_derivatives(TargetId::RadvW64, true, true)), key(&with_derivatives(TargetId::RadvW64, true, false)));
    }

    #[test]
    fn compute_quad_derivatives_translate_only_with_the_linear_derivative_group() {
        let container = quad_dpp_kernel();
        let candidate = compute_candidate("quad_dpp", &container);
        let catalog = catalog_of(&[&container]);
        for target in [TargetId::Rtx4090W32, TargetId::RadvW64] {
            let outcome = |p: TargetDeviceProfile| {
                let profiles = BTreeMap::from([(target, p)]);
                let contracts = uniform_float_contracts(&profiles, FloatContract::Exact);
                translate_stage1_batch_with(std::slice::from_ref(&candidate), &catalog, &profiles, &contracts)
                    .remove(&(candidate.case_id.clone(), target))
                    .unwrap()
            };
            let set = match outcome(with_derivatives(target, false, true)) {
                TranslationOutcome::Ok(set) => set,
                other => panic!("{target}: a quad DPP compute shader must translate with the linear derivative group: {other:?}"),
            };
            let words = &set.stages[0].spirv_words;
            let need = crate::gpu::spirv_compute_derivatives(words).unwrap();
            assert!(need.linear && need.ext_khr, "{target}: {need:?}");
            assert_eq!(check_compute_derivatives(words, &with_derivatives(target, false, true)), Ok(()));
            assert!(
                matches!(check_compute_derivatives(words, &with_derivatives(target, true, false)), Err(StageFailure::Unsupported(m)) if m.contains("computeDerivativeGroupLinear")),
                "{target}: a device without the linear feature cannot run the module"
            );
            let refused = outcome(with_derivatives(target, true, false));
            assert!(
                matches!(&refused, TranslationOutcome::HardFailure(m) | TranslationOutcome::Unsupported(m) if m.contains("unsupported quad mode")),
                "{target}: {refused:?}"
            );
        }
    }

    #[test]
    fn translation_key_requests_the_float_contract_and_never_shares_a_slot_across_contracts() {
        use crate::gpu::{VENDOR_AMD, VENDOR_NVIDIA};
        let candidate = compute_candidate("loop", &loop_kernel());
        let prof = |target, vendor_id| TargetDeviceProfile { vendor_id, ..profile(target) };
        let key = |p: &TargetDeviceProfile, c| TranslationKey::for_stage(&candidate, StageRole::Compute, 1, p, true, c);
        let strict = selector::strict_float_env() == Some("1");
        let nv = prof(TargetId::Rtx4090W32, VENDOR_NVIDIA);
        let expected = if strict { FloatContract::Exact } else { FloatContract::NvObservation };
        assert_eq!(run_float_contract(&nv), expected);
        for (target, vendor) in [
            (TargetId::RadvW64, VENDOR_AMD),
            (TargetId::RadvW32, VENDOR_AMD),
            (TargetId::RadvW64, VENDOR_NVIDIA),
        ] {
            assert_eq!(run_float_contract(&prof(target, vendor)), FloatContract::Exact, "{target} {vendor:#x}");
        }
        let profiles = BTreeMap::from([(TargetId::Rtx4090W32, nv.clone()), (TargetId::RadvW64, prof(TargetId::RadvW64, VENDOR_AMD))]);
        assert_eq!(run_float_contracts(&profiles)[&TargetId::Rtx4090W32], expected);
        assert!(uniform_float_contracts(&profiles, FloatContract::Exact).values().all(|&c| c == FloatContract::Exact));
        let exact = key(&nv, FloatContract::Exact);
        let relaxed = key(&nv, FloatContract::NvObservation);
        assert_eq!((exact.float_contract(), exact.options().float_contract), (FloatContract::Exact, FloatContract::Exact));
        assert_eq!(
            (relaxed.float_contract(), relaxed.options().float_contract),
            (FloatContract::NvObservation, FloatContract::NvObservation)
        );
        assert_ne!(exact, relaxed, "relaxed and exact translations of one NV profile are different keys");
        assert_eq!(TranslationKey { relaxed_float: true, ..exact }, relaxed, "the contract is the only difference");
    }

    #[test]
    fn explicit_exact_and_nv_observation_translations_attest_on_one_nv_profile() {
        use crate::gpu::VENDOR_NVIDIA;
        let candidate = compute_candidate("loop", &loop_kernel());
        let hash = candidate.stage_hashes[0].1;
        let container = loop_kernel();
        let catalog = catalog_of(&[&container]);
        let nv = TargetDeviceProfile { vendor_id: VENDOR_NVIDIA, ..profile(TargetId::Rtx4090W32) };
        let profiles = BTreeMap::from([(TargetId::Rtx4090W32, nv)]);
        for contract in [FloatContract::Exact, FloatContract::NvObservation] {
            let contracts = uniform_float_contracts(&profiles, contract);
            let out = translate_stage1_batch_with(std::slice::from_ref(&candidate), &catalog, &profiles, &contracts);
            let TranslationOutcome::Ok(set) = &out[&(candidate.case_id.clone(), TargetId::Rtx4090W32)] else {
                panic!("{contract:?}: {:?}", out.values().next());
            };
            assert!(!set.stages[0].spirv_words.is_empty(), "{contract:?}");
            let key = TranslationKey::for_stage(&candidate, StageRole::Compute, hash, &profiles[&TargetId::Rtx4090W32], true, contract);
            let selected = vesuvite_shader::translate_selected_with(&container, &key.options(), vesuvite_shader::Validation::Required).unwrap();
            assert_eq!(selector::attest_float_contract(&selected, contract), Ok(()), "{contract:?}");
            let other = if contract == FloatContract::Exact { FloatContract::NvObservation } else { FloatContract::Exact };
            assert!(selector::attest_float_contract(&selected, other).is_err(), "{contract:?} must not attest as {other:?}");
        }
        let missing = translate_stage1_batch_with(std::slice::from_ref(&candidate), &catalog, &profiles, &BTreeMap::new());
        assert!(
            matches!(&missing[&(candidate.case_id.clone(), TargetId::Rtx4090W32)], TranslationOutcome::HardFailure(m) if m.contains("no float contract")),
            "{missing:?}"
        );
    }

    #[test]
    fn translation_key_selects_and_attests_robust_ssbo_loads() {
        let candidate = compute_candidate("loop", &loop_kernel());
        assert!(robust_ssbo_loads_for(true, None));
        assert!(robust_ssbo_loads_for(true, Some("1")));
        assert!(!robust_ssbo_loads_for(true, Some("0")));
        assert!(!robust_ssbo_loads_for(false, None));

        let admitted = TargetDeviceProfile { pipeline_robustness_ssbo2: true, ..profile(TargetId::Rtx4090W32) };
        let denied = TargetDeviceProfile { pipeline_robustness_ssbo2: false, ..profile(TargetId::Rtx4090W32) };
        let k_v2_on = TranslationKey::for_stage(&candidate, StageRole::Compute, 1, &admitted, true, run_float_contract(&admitted));
        let k_v2_off = TranslationKey::for_stage(&candidate, StageRole::Compute, 1, &denied, true, run_float_contract(&denied));
        let env_on = super::super::vk_device::parse_robust_ssbo_loads_env(robust_ssbo_loads_env());
        assert_eq!(k_v2_on.robust_ssbo_loads, env_on);
        assert_eq!(k_v2_on.options().robust_ssbo_loads, env_on);
        assert!(!k_v2_off.robust_ssbo_loads && !k_v2_off.options().robust_ssbo_loads);
        let flipped = TranslationKey { robust_ssbo_loads: !k_v2_on.robust_ssbo_loads, ..k_v2_on };
        assert_ne!(k_v2_on, flipped);
        assert_ne!(k_v2_on.options().robust_ssbo_loads, flipped.options().robust_ssbo_loads);

        let container = loop_kernel();
        let v2_sel = vesuvite_shader::translate_selected_with(
            &container,
            &SpirvOptions {
                compiler: CompilerProvenance::V2,
                host_wave: Some(Width::W32),
                robust_ssbo_loads: true,
                ..SpirvOptions::default()
            },
            vesuvite_shader::Validation::Required,
        )
        .expect("v2 translate");
        assert_eq!(attest_robust_ssbo_loads(&v2_sel, true), Ok(()));
        assert!(attest_robust_ssbo_loads(&v2_sel, false).unwrap_err().contains("robust_ssbo_loads=false"));
        let mut no_id = v2_sel;
        no_id.translation_identity = None;
        assert!(attest_robust_ssbo_loads(&no_id, true).unwrap_err().contains("no identity"));
        assert!(selected_loop_caps(&no_id).unwrap_err().contains("identity missing"));
    }

    #[test]
    fn translation_key_carries_and_attests_the_host_float_options() {
        let container = loop_kernel();
        let candidate = compute_candidate("loop", &container);
        let key = |p: &TargetDeviceProfile| TranslationKey::for_stage(&candidate, StageRole::Compute, 1, p, true, FloatContract::Exact);
        let flips: [fn(&mut HostFloatOptions); 5] = [
            |f| f.native_half ^= true,
            |f| f.ftz32 ^= true,
            |f| f.preserve32 ^= true,
            |f| f.float_controls_32_only ^= true,
            |f| f.host_isa_rdna2_aco ^= true,
        ];
        for target in [TargetId::Rtx4090W32, TargetId::RadvW64, TargetId::RadvW32] {
            let base = profile(target);
            let k = key(&base);
            assert_eq!(k.host_float, base.host_float, "{target}");
            assert_eq!(HostFloatOptions::of_options(&k.options()), base.host_float, "{target}");
            let mut selected = vesuvite_shader::translate_selected_with(&container, &k.options(), vesuvite_shader::Validation::Required).expect("v2 translate");
            assert_eq!(attest_host_float(&selected, k.host_float), Ok(()), "{target}");
            for (i, flip) in flips.iter().enumerate() {
                let mut other = base.clone();
                flip(&mut other.host_float);
                let o = key(&other);
                assert_ne!(o, k, "{target}: flag #{i} must not share a translation slot");
                assert_ne!(o.options(), k.options(), "{target}: flag #{i} must reach the options");
                let err = attest_host_float(&selected, o.host_float).unwrap_err();
                assert!(err.contains("requested host float options"), "{target} #{i}: {err}");
            }
            selected.translation_identity = None;
            assert!(attest_host_float(&selected, k.host_float).unwrap_err().contains("no identity"));
        }
        assert_ne!(profile(TargetId::Rtx4090W32).host_float, profile(TargetId::RadvW32).host_float);
    }

    #[test]
    fn translation_key_pins_each_width_the_target_can_pin_into_v2_options() {
        use vesuvite_shader::emit_spirv::SubgroupPinStages as P;
        let candidate = compute_candidate("loop", &loop_kernel());
        let key_for = |target| {
            TranslationKey::for_stage(
                &candidate,
                StageRole::Compute,
                1,
                &profile(target),
                true,
                FloatContract::Exact,
            )
        };
        let radv = key_for(TargetId::RadvW64);
        let opts = radv.options();
        let mask = P::RADV_DEFAULT.0;
        assert_eq!(opts.pin32_stages, Some(P(mask)));
        assert_eq!(opts.pin64_stages, Some(P(mask)));
        let v2 = vesuvite_shader::v2_options(&opts).expect("v2 options");
        assert_eq!((v2.target.pin32_stages, v2.target.pin64_stages), (mask, mask));
        assert_ne!(v2.target.pin32_stages & P::CS, 0);

        let nv = key_for(TargetId::Rtx4090W32);
        let opts = nv.options();
        let nv_mask = P::ALL.0 & !P::LS;
        assert_eq!(opts.pin32_stages, Some(P(nv_mask)));
        assert_eq!(opts.pin64_stages, Some(P(0)));
        let v2 = vesuvite_shader::v2_options(&opts).expect("v2 options");
        assert_eq!((v2.target.pin32_stages, v2.target.pin64_stages), (nv_mask, 0));

        let radv32 = key_for(TargetId::RadvW32);
        let opts = radv32.options();
        let radv_mask = P::RADV_DEFAULT.0;
        assert_eq!(opts.pin32_stages, Some(P(radv_mask)));
        assert_eq!(opts.pin64_stages, Some(P(0)));
        let v2 = vesuvite_shader::v2_options(&opts).expect("v2 options");
        assert_eq!((v2.target.pin32_stages, v2.target.pin64_stages), (radv_mask, 0));
    }

    fn verified_prov(accesses: Vec<AccessProvenance>) -> VerifiedProvenance {
        VerifiedProvenance {
            compiler_verified: true,
            accesses: Some(accesses),
            loop_caps: Vec::new(),
            loop_cap_guards: Some(Vec::new()),
            has_loop_back_edges: false,
            has_loop_report: false,
        }
    }

    fn access(
        kind: DescKind,
        role: AccessRole,
        arms: Vec<ProvenanceArm>,
        bounds_verified: bool,
    ) -> AccessProvenance {
        let texel = match kind {
            DescKind::Image(_) | DescKind::TypedBuffer => Some(AccessTexel::Float),
            DescKind::Buffer | DescKind::Sampler | DescKind::Bvh => None,
        };
        let storage = matches!(kind, DescKind::Image(_) | DescKind::TypedBuffer)
            && matches!(role, AccessRole::Write | AccessRole::Atomic);
        AccessProvenance {
            offset: 0,
            kind,
            role,
            arms,
            bounds_verified,
            non_uniform: false,
            storage,
            texel,
            depth: false,
            title_limit: None,
        }
    }

    fn table_resource(kind: ResourceType, slot: u8, entry: u32) -> UsedResource {
        UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: entry * 8,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot,
        }
    }

    fn empty_stage_reqs(role: StageRole) -> TranslatedStageRequirements {
        TranslatedStageRequirements {
            stage: role,
            shader_hash: 0xdead_beef,
            user_data: Vec::new(),
            push_plan: None,
            user_data_dwords: 0,
            uses_bda_user_data: false,
            uses_root_table: false,
            uses_globals_table: false,
            native_layout_indices: BTreeMap::new(),
            host_word_base: 0,
            root_bindings: Vec::new(),
            required_table_slots: BTreeSet::new(),
            half_views: BTreeSet::new(),
            required_sampler_table_slots: BTreeSet::new(),
            sampler_table_root_slots: BTreeSet::new(),
            sampler_heap_const_slots: BTreeSet::new(),
            sampler_heap_dynamic: false,
            unused_native_layout_dwords: BTreeSet::new(),
            raw_buffer_table_slots: BTreeSet::new(),
            structured_strides: BTreeMap::new(),
            set0_accesses: Vec::new(),
            proven_set0_slots: Vec::new(),
            reflected_images: Vec::new(),
            table_image_usages: BTreeMap::new(),
            dynamic_heap_unsafe: false,
            diff_heap_compat: DiffHeapCompat::default(),
            uses_dynamic_sampler_heap: false,
            uses_rtas: false,
            uses_global_memory_or_pool: false,
            uses_shifts_table: false,
            uses_strides_table: false,
            input_semantics: Vec::new(),
            output_semantics: Vec::new(),
            prim_output_semantics: Vec::new(),
            required_subgroup_size: None,
            compute_workgroup_size: Some([64, 1, 1]),
            shared_memory_bytes: 0,
            mesh_output_vertices: None,
            mesh_output_primitives: None,
            loop_report_store_emitted: false,
            has_loop_backedge: false,
            verified_loop_cap_guards: BTreeSet::new(),
            loop_caps: LoopCapProvenance::Emitted(Vec::new()),
        }
    }

    #[test]
    fn unverified_provenance_fails_closed() {
        let mut unverified = verified_prov(Vec::new());
        unverified.compiler_verified = false;
        assert!(
            set0_accesses_from_provenance(&unverified, &[], &[], REPLAY_LOOP_REPORT_SLOT)
                .unwrap_err()
                .contains("not compiler-verified")
        );
        assert!(
            loop_cap_evidence_from_provenance(&unverified)
                .unwrap_err()
                .contains("not compiler-verified")
        );

        let mut no_accesses = verified_prov(Vec::new());
        no_accesses.accesses = None;
        assert!(
            set0_accesses_from_provenance(&no_accesses, &[], &[], REPLAY_LOOP_REPORT_SLOT)
                .unwrap_err()
                .contains("missing verified descriptor accesses")
        );

        let mut no_guards = verified_prov(Vec::new());
        no_guards.loop_cap_guards = None;
        assert!(
            set0_accesses_from_provenance(&no_guards, &[], &[], REPLAY_LOOP_REPORT_SLOT)
                .unwrap_err()
                .contains("missing verified loop-cap guards")
        );
        assert!(
            loop_cap_evidence_from_provenance(&no_guards)
                .unwrap_err()
                .contains("missing verified loop-cap guards")
        );

        let container = loop_kernel();
        let (selected, mut provenance) = vesuvite_shader::translate_selected_with_provenance(
            &container,
            &SpirvOptions {
                compiler: CompilerProvenance::V2,
                host_wave: Some(Width::W32),
                ..SpirvOptions::default()
            },
            vesuvite_shader::Validation::Required,
        )
        .expect("v2 translate with provenance");
        assert_eq!(verify_compiler_provenance(&selected, &provenance), Ok(()));
        provenance.loop_caps.push(LoopCap { offset: 0xdead, limit: 9999 });
        assert!(
            verify_compiler_provenance(&selected, &provenance)
                .unwrap_err()
                .contains("selected loop_caps")
        );
    }

    #[test]
    fn dynamic_and_unbounded_provenance_arms_fail_closed() {
        let cases: [(&str, AccessProvenance); 9] = [
            (
                "TableDynamic",
                access(DescKind::Buffer, AccessRole::Read, vec![ProvenanceArm::TableDynamic { slot: 0 }], true),
            ),
            (
                "HeapDynamic",
                access(DescKind::Buffer, AccessRole::Write, vec![ProvenanceArm::HeapDynamic], true),
            ),
            (
                "Heap entry",
                access(DescKind::Buffer, AccessRole::Read, vec![ProvenanceArm::Heap { entry: 2 }], true),
            ),
            (
                "multi-entry table",
                access(
                    DescKind::Buffer,
                    AccessRole::Read,
                    vec![ProvenanceArm::Table { slot: 0, entry: 1 }, ProvenanceArm::Table { slot: 0, entry: 2 }],
                    true,
                ),
            ),
            (
                "multi-root table",
                access(
                    DescKind::Buffer,
                    AccessRole::Read,
                    vec![ProvenanceArm::Table { slot: 0, entry: 1 }, ProvenanceArm::Table { slot: 1, entry: 1 }],
                    true,
                ),
            ),
            (
                "table with live direct arm",
                access(
                    DescKind::Buffer,
                    AccessRole::Read,
                    vec![ProvenanceArm::Table { slot: 0, entry: 1 }, ProvenanceArm::Direct(5)],
                    true,
                ),
            ),
            (
                "unverified bounds",
                access(DescKind::Buffer, AccessRole::Read, vec![ProvenanceArm::Table { slot: 0, entry: 1 }], false),
            ),
            (
                "empty arms",
                access(DescKind::Buffer, AccessRole::Read, Vec::new(), true),
            ),
            (
                "root arm on non-buffer",
                access(
                    DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false }),
                    AccessRole::Write,
                    vec![ProvenanceArm::Root { slot: 0 }],
                    true,
                ),
            ),
        ];
        for (label, ap) in cases {
            let accesses =
                set0_accesses_from_provenance(&verified_prov(vec![ap]), &[], &[], REPLAY_LOOP_REPORT_SLOT).unwrap();
            assert_eq!(accesses.len(), 1, "{label}");
            assert_eq!(accesses[0].slot, ProvenSlot::DynamicOrUnknown, "{label}");
            let mut req = empty_stage_reqs(StageRole::Compute);
            req.proven_set0_slots = accesses.iter().map(|a| (a.binding, a.slot)).collect();
            assert_eq!(
                super::super::admit::check_proven_slots(&req),
                Err(ExclusionReason::DynamicOrDirectHeapAccess),
                "{label}"
            );
        }

        let valid = verified_prov(vec![
            access(DescKind::Buffer, AccessRole::Read, vec![ProvenanceArm::Root { slot: 0 }], true),
            access(DescKind::Sampler, AccessRole::Sample, vec![ProvenanceArm::ImmediateSampler], true),
            access(
                DescKind::Buffer,
                AccessRole::Write,
                vec![ProvenanceArm::Table { slot: 7, entry: 2 }, ProvenanceArm::Direct(REPLAY_VIEW_NULL)],
                true,
            ),
            access(DescKind::Sampler, AccessRole::Sample, vec![ProvenanceArm::HeapDynamic], true),
            access(DescKind::Bvh, AccessRole::Read, vec![ProvenanceArm::Table { slot: 2, entry: 0 }], true),
        ]);
        let accesses = set0_accesses_from_provenance(&valid, &[], &[], REPLAY_LOOP_REPORT_SLOT).unwrap();
        assert_eq!(
            accesses,
            vec![
                Set0Access {
                    binding: BIND_STORAGE_BUFFER,
                    slot: ProvenSlot::Table { root_slot: 7, table_slot: 2 },
                    image: None,
                    stored: true,
                },
                Set0Access {
                    binding: BIND_SAMPLER_HEAP,
                    slot: ProvenSlot::DynamicOrUnknown,
                    image: None,
                    stored: false,
                },
                Set0Access {
                    binding: BIND_TLAS,
                    slot: ProvenSlot::Table { root_slot: 2, table_slot: 0 },
                    image: None,
                    stored: false,
                },
            ]
        );
    }

    #[test]
    fn image_and_typed_buffer_provenance_resolves_sampled_vs_storage_bindings() {
        let img2d = DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false });
        let sampled_2d = ReflectedImageAccess {
            binding: BIND_SAMPLED_IMAGE,
            dim: dim::DIM_2D,
            arrayed: false,
            multisampled: false,
            sampled: 1,
        };
        let storage_2d = ReflectedImageAccess {
            binding: BIND_STORAGE_IMAGE,
            dim: dim::DIM_2D,
            arrayed: false,
            multisampled: false,
            sampled: 2,
        };
        let both_2d = [sampled_2d, storage_2d];
        let resources = [
            table_resource(ResourceType::Srv, 1, 0),
            table_resource(ResourceType::Uav, 1, 1),
            table_resource(ResourceType::Uav, 1, 2),
            table_resource(ResourceType::Srv, 2, 0),
            table_resource(ResourceType::Uav, 2, 1),
        ];

        let prov = verified_prov(vec![
            access(img2d, AccessRole::Read, vec![ProvenanceArm::Table { slot: 1, entry: 0 }], true),
            AccessProvenance {
                storage: true,
                ..access(img2d, AccessRole::Read, vec![ProvenanceArm::Table { slot: 1, entry: 1 }], true)
            },
            access(img2d, AccessRole::Write, vec![ProvenanceArm::Table { slot: 1, entry: 2 }], true),
            access(img2d, AccessRole::Sample, vec![ProvenanceArm::Table { slot: 1, entry: 2 }], true),
            access(img2d, AccessRole::Read, vec![ProvenanceArm::Table { slot: 1, entry: 9 }], true),
            AccessProvenance {
                storage: true,
                ..access(img2d, AccessRole::Read, vec![ProvenanceArm::Table { slot: 1, entry: 10 }], true)
            },
            access(DescKind::TypedBuffer, AccessRole::Read, vec![ProvenanceArm::Table { slot: 2, entry: 0 }], true),
            AccessProvenance {
                storage: true,
                ..access(DescKind::TypedBuffer, AccessRole::Read, vec![ProvenanceArm::Table { slot: 2, entry: 1 }], true)
            },
            access(DescKind::TypedBuffer, AccessRole::Write, vec![ProvenanceArm::Table { slot: 2, entry: 1 }], true),
            access(DescKind::TypedBuffer, AccessRole::Read, vec![ProvenanceArm::Table { slot: 2, entry: 9 }], true),
            AccessProvenance {
                storage: true,
                ..access(DescKind::TypedBuffer, AccessRole::Read, vec![ProvenanceArm::Table { slot: 2, entry: 10 }], true)
            },
        ]);
        let accesses =
            set0_accesses_from_provenance(&prov, &resources, &both_2d, REPLAY_LOOP_REPORT_SLOT).unwrap();
        let usages = table_image_usages(&accesses);
        assert_eq!(
            usages,
            BTreeMap::from([
                ((1, 0), ImageBindingUsage { sampled: true, storage: false }),
                ((1, 1), ImageBindingUsage { sampled: false, storage: true }),
                ((1, 2), ImageBindingUsage { sampled: true, storage: true }),
                ((1, 9), ImageBindingUsage { sampled: true, storage: false }),
                ((1, 10), ImageBindingUsage { sampled: false, storage: true }),
            ])
        );
        let texel_bindings = |entry: u32| -> Vec<u32> {
            accesses
                .iter()
                .filter(|a| a.slot == ProvenSlot::Table { root_slot: 2, table_slot: entry })
                .map(|a| a.binding)
                .collect()
        };
        assert_eq!(texel_bindings(0), vec![BIND_UNIFORM_TEXEL]);
        assert_eq!(texel_bindings(1), vec![BIND_STORAGE_TEXEL, BIND_STORAGE_TEXEL]);
        assert_eq!(texel_bindings(9), vec![BIND_UNIFORM_TEXEL]);
        assert_eq!(texel_bindings(10), vec![BIND_STORAGE_TEXEL]);

        let uav_read_via_sampled = verified_prov(vec![access(
            img2d,
            AccessRole::Read,
            vec![ProvenanceArm::Table { slot: 1, entry: 1 }],
            true,
        )]);
        let only_sampled =
            set0_accesses_from_provenance(&uav_read_via_sampled, &resources, &[sampled_2d], REPLAY_LOOP_REPORT_SLOT)
                .unwrap();
        assert_eq!(only_sampled[0].binding, BIND_SAMPLED_IMAGE);
        assert_eq!(only_sampled[0].image, Some(sampled_2d));
    }

    #[test]
    fn loop_cap_provenance_disagreement_and_uninstrumented_guard_fail_closed() {
        let cs = stage_loop_limit(StageRole::Compute);
        let mut uninstrumented = verified_prov(Vec::new());
        uninstrumented.loop_caps = vec![LoopCap { offset: 0x10, limit: cs }];
        uninstrumented.loop_cap_guards = Some(vec![LoopCapGuard { offset: 0x10, limit: cs, has_report: false }]);
        uninstrumented.has_loop_back_edges = true;
        uninstrumented.has_loop_report = false;
        let (guards, backedge, report) = loop_cap_evidence_from_provenance(&uninstrumented).unwrap();
        assert_eq!((guards, backedge, report), (BTreeSet::from([cs]), true, false));

        let mut req = empty_stage_reqs(StageRole::Compute);
        req.verified_loop_cap_guards = BTreeSet::from([cs]);
        req.has_loop_backedge = true;
        req.loop_report_store_emitted = false;
        req.loop_caps = emitted([cs]);
        let stage_set = |req: TranslatedStageRequirements| TranslatedStageSet {
            stages: vec![TranslatedStageModule {
                role: req.stage,
                shader_hash: req.shader_hash,
                spirv_words: Vec::new(),
                static_samplers: Vec::new(),
                required_subgroup_size: None,
                requirements: req,
            }],
            rect_list_gs_words: None,
            stage_waves: BTreeMap::from([(StageRole::Compute, StageWaveEvidence::FixedHardware { wave: 32 })]),
        };
        let err = super::super::admit::check_loop_instrumentation(
            &CaseId("cap0:cs.uninstrumented#0".into()),
            TargetId::Rtx4090W32,
            &stage_set(req.clone()),
            true,
        )
        .unwrap_err();
        assert!(err.contains("no loop-report store"), "{err}");

        let mut partial_report = uninstrumented.clone();
        partial_report.has_loop_report = true;
        partial_report.loop_cap_guards = Some(vec![
            LoopCapGuard { offset: 0x10, limit: cs, has_report: true },
            LoopCapGuard { offset: 0x20, limit: cs, has_report: false },
        ]);
        let (_, _, partial) = loop_cap_evidence_from_provenance(&partial_report).unwrap();
        assert!(!partial, "every guard must have has_report");

        let mut instrumented = uninstrumented;
        instrumented.has_loop_report = true;
        instrumented.loop_cap_guards = Some(vec![LoopCapGuard { offset: 0x10, limit: cs, has_report: true }]);
        let (guards, backedge, report) = loop_cap_evidence_from_provenance(&instrumented).unwrap();
        assert_eq!((guards, backedge, report), (BTreeSet::from([cs]), true, true));
        let accesses = set0_accesses_from_provenance(&instrumented, &[], &[], REPLAY_LOOP_REPORT_SLOT).unwrap();
        assert!(accesses.contains(&Set0Access {
            binding: BIND_STORAGE_BUFFER,
            slot: ProvenSlot::ExactConst(REPLAY_LOOP_REPORT_SLOT),
            image: None,
            stored: true,
        }));

        let verify = |r: TranslatedStageRequirements| {
            super::super::admit::verify_loop_cap_provenance(
                &CaseId("cap0:cs.cap#0".into()),
                TargetId::Rtx4090W32,
                &stage_set(r),
            )
        };
        assert_eq!(verify(req.clone()), Ok(()));
        let mut missing_emit = req.clone();
        missing_emit.loop_caps = emitted([]);
        assert!(verify(missing_emit).unwrap_err().contains("without emitted provenance"));
        let mut missing_guard = req.clone();
        missing_guard.verified_loop_cap_guards.clear();
        assert!(verify(missing_guard).unwrap_err().contains("no matching verified guard"));
        let mut low_cap = req;
        low_cap.verified_loop_cap_guards = BTreeSet::from([cs - 1]);
        low_cap.loop_caps = emitted([cs - 1]);
        assert!(verify(low_cap).unwrap_err().contains("below the stage floor"));
    }

    #[test]
    fn loop_report_slot_uses_stage_layout_after_scope_guard_drops() {
        use super::super::admit::{check_proven_slots_for_heap, slot_allowed_for_heap};
        use super::super::types::ReplayMode;

        let default_layout = ReplayHeapLayout::default();
        let heap_layout = ReplayHeapLayout::for_max_heap_slot(Some(10)).unwrap();
        assert_eq!(default_layout.loop_report_slot(), REPLAY_LOOP_REPORT_SLOT);
        assert_eq!(heap_layout.loop_report_slot(), 13);

        {
            let held = lock_translator();
            let prior = TranslatorGlobals::current();
            TranslatorGlobals { title_limit: 0, heap_limit: 0 }.install();
            let scope = TranslatorScopeGuard::enter_with_limits(&held, heap_layout);
            assert_eq!(TranslatorGlobals::current().title_limit + 2, heap_layout.loop_report_slot());
            drop(scope);
            assert_eq!(TranslatorGlobals::current().title_limit, 0, "the guard gives back what was there");

            let mut prov = verified_prov(Vec::new());
            prov.has_loop_report = true;
            let req = empty_stage_reqs(StageRole::Compute);
            for (layout, has_heap) in [(default_layout, false), (heap_layout, true)] {
                let accesses = set0_accesses_from_provenance(&prov, &[], &[], layout.loop_report_slot()).unwrap();
                assert_eq!(accesses.len(), 1);
                assert_eq!(accesses[0].slot, ProvenSlot::ExactConst(layout.loop_report_slot()));
                assert_ne!(accesses[0].slot, ProvenSlot::ExactConst(2));
                assert_eq!(
                    slot_allowed_for_heap(BIND_STORAGE_BUFFER, accesses[0].slot, &req, ReplayMode::Diff, layout, has_heap),
                    Ok(())
                );
            }
            assert_eq!(
                slot_allowed_for_heap(
                    BIND_STORAGE_BUFFER,
                    ProvenSlot::ExactConst(2),
                    &req,
                    ReplayMode::Diff,
                    default_layout,
                    false
                ),
                Err(ExclusionReason::DynamicOrDirectHeapAccess)
            );
            prior.install();
        }

        let container = loop_kernel();
        let catalog = catalog_of(&[&container]);
        let profiles = BTreeMap::from([(TargetId::Rtx4090W32, profile(TargetId::Rtx4090W32))]);
        let contracts = uniform_float_contracts(&profiles, FloatContract::Exact);
        let mut c_default = compute_candidate("loop_default", &container);
        c_default.heap_layout = default_layout;
        let mut c_heap = compute_candidate("loop_heap", &container);
        c_heap.heap_layout = heap_layout;
        let out = translate_stage1_batch_with(&[c_default.clone(), c_heap.clone()], &catalog, &profiles, &contracts);
        let report = emit::loop_report();
        for (cand, has_heap) in [(&c_default, false), (&c_heap, true)] {
            let TranslationOutcome::Ok(set) = &out[&(cand.case_id.clone(), TargetId::Rtx4090W32)] else {
                panic!("{}: {:?}", cand.case_id, out[&(cand.case_id.clone(), TargetId::Rtx4090W32)]);
            };
            let req = &set.stages[0].requirements;
            let expected = (BIND_STORAGE_BUFFER, ProvenSlot::ExactConst(cand.heap_layout.loop_report_slot()));
            assert_eq!(req.proven_set0_slots.contains(&expected), report, "{}: {:?}", cand.case_id, req.proven_set0_slots);
            assert!(
                !req.proven_set0_slots.contains(&(BIND_STORAGE_BUFFER, ProvenSlot::ExactConst(2))),
                "{}: must not record stale post-drop slot 2",
                cand.case_id
            );
            assert_eq!(check_proven_slots_for_heap(req, ReplayMode::Diff, cand.heap_layout, has_heap), Ok(()));
        }
    }

    #[test]
    fn sampler_provenance_splits_table_heap_const_and_dynamic() {
        let sampler_res = UsedResource {
            kind: ResourceType::Sampler,
            root: RootType::Table,
            table_offset_dwords: 12,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 4,
        };
        let imm_only = verified_prov(vec![access(
            DescKind::Sampler,
            AccessRole::Sample,
            vec![ProvenanceArm::ImmediateSampler],
            true,
        )]);
        let imm_accesses =
            set0_accesses_from_provenance(&imm_only, &[], &[], REPLAY_LOOP_REPORT_SLOT).unwrap();
        assert_eq!(
            sampler_provenance_from_verified(&imm_only, &[], &imm_accesses),
            SamplerProvenanceSummary::default()
        );

        let const_and_table = verified_prov(vec![
            access(
                DescKind::Sampler,
                AccessRole::Sample,
                vec![ProvenanceArm::ImmediateSampler, ProvenanceArm::Heap { entry: 9 }],
                true,
            ),
            access(
                DescKind::Sampler,
                AccessRole::Sample,
                vec![ProvenanceArm::Table { slot: 2, entry: 5 }],
                true,
            ),
            access(
                DescKind::Buffer,
                AccessRole::Read,
                vec![ProvenanceArm::Table { slot: 1, entry: 0 }],
                true,
            ),
        ]);
        let accesses = set0_accesses_from_provenance(
            &const_and_table,
            &[sampler_res],
            &[],
            REPLAY_LOOP_REPORT_SLOT,
        )
        .unwrap();
        let summary = sampler_provenance_from_verified(&const_and_table, &[sampler_res], &accesses);
        assert_eq!(summary.required_sampler_table_slots, BTreeSet::from([(2, 5), (4, 3)]));
        assert_eq!(summary.sampler_table_root_slots, BTreeSet::from([2, 4]));
        assert_eq!(summary.sampler_heap_const_slots, BTreeSet::from([9]));
        assert!(!summary.sampler_heap_dynamic);

        for (label, prov) in [
            (
                "heap_dynamic",
                verified_prov(vec![access(
                    DescKind::Sampler,
                    AccessRole::Sample,
                    vec![ProvenanceArm::HeapDynamic],
                    true,
                )]),
            ),
            (
                "table_dynamic",
                verified_prov(vec![access(
                    DescKind::Sampler,
                    AccessRole::Sample,
                    vec![ProvenanceArm::TableDynamic { slot: 3 }],
                    true,
                )]),
            ),
            (
                "unverified_bounds",
                verified_prov(vec![access(
                    DescKind::Sampler,
                    AccessRole::Sample,
                    vec![ProvenanceArm::Heap { entry: 1 }],
                    false,
                )]),
            ),
        ] {
            let acc = set0_accesses_from_provenance(&prov, &[], &[], REPLAY_LOOP_REPORT_SLOT).unwrap();
            let s = sampler_provenance_from_verified(&prov, &[], &acc);
            assert!(s.sampler_heap_dynamic, "{label}: {s:?}");
        }
    }

    #[test]
    fn unused_native_layout_dwords_collects_unread_constants_and_tables_within_bound() {
        use vesuvite_shader::emit::UserData;
        use vesuvite_shader::{ComputeIo, RootParam, StageIo};

        let rp = |root, slot, user_data, sgprs| RootParam {
            root,
            table_offset_dwords: 0,
            sgprs,
            base_register: 0,
            user_data,
            slot,
        };
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 4,
            layout: vec![
                rp(RootType::Constants, 0, 0, 4),
                rp(RootType::Table, 1, 4, 1),
                rp(RootType::Descriptor, 2, 5, 2),
                rp(RootType::Constants, 3, 7, 2),
            ],
            used: Vec::new(),
            io: StageIo::Cs(ComputeIo { rsrc2: 8 << 1, threads: [64, 1, 1] }),
            code: Vec::new(),
        };
        let (indices, _) = native_layout_indices(&native);
        let user_data = vec![
            UserData { index: 0, slot: 0, root: RootType::Constants, dword: 0 },
            UserData { index: 2, slot: 0, root: RootType::Constants, dword: 2 },
        ];
        assert_eq!(
            unused_native_layout_dwords(&indices, &user_data, 8),
            BTreeSet::from([1, 3, 4, 7])
        );

        let spilled = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 4,
            layout: vec![rp(RootType::Constants, 0, 16, 3), rp(RootType::Table, 1, 19, 1)],
            used: Vec::new(),
            io: StageIo::Cs(ComputeIo { rsrc2: 2 << 1, threads: [64, 1, 1] }),
            code: Vec::new(),
        };
        assert!(spilled.is_spilled());
        let (spilled_indices, _) = native_layout_indices(&spilled);
        let spilled_ud = vec![UserData { index: 0, slot: 0, root: RootType::Constants, dword: 0 }];
        assert_eq!(
            unused_native_layout_dwords(&spilled_indices, &spilled_ud, 4),
            BTreeSet::from([1, 2, 3])
        );
    }

    #[test]
    fn classify_table_resources_routes_stride_one_to_raw_buffers() {
        let with_stride = |kind, slot, entry, stride| UsedResource {
            stride,
            ..table_resource(kind, slot, entry)
        };
        let resources = vec![
            with_stride(ResourceType::Uav, 0, 1, 1),
            with_stride(ResourceType::Srv, 0, 2, 1),
            with_stride(ResourceType::Srv, 0, 3, 16),
            with_stride(ResourceType::Uav, 0, 4, 0),
            with_stride(ResourceType::Cbv, 0, 5, 1),
            UsedResource {
                kind: ResourceType::Sampler,
                root: RootType::Table,
                table_offset_dwords: 4,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 1,
            },
        ];
        let (views, strides, raw) = classify_table_resources(&resources);
        assert_eq!(views, BTreeSet::from([(0, 1), (0, 2), (0, 3), (0, 4), (0, 5)]));
        assert_eq!(strides, BTreeMap::from([((0, 3), 16)]));
        assert_eq!(raw, BTreeSet::from([(0, 1), (0, 2)]));

        let empty = empty_stage_reqs(StageRole::Compute);
        assert!(empty.required_sampler_table_slots.is_empty());
        assert!(empty.sampler_table_root_slots.is_empty());
        assert!(empty.sampler_heap_const_slots.is_empty());
        assert!(!empty.sampler_heap_dynamic);
        assert!(empty.unused_native_layout_dwords.is_empty());
        assert!(empty.raw_buffer_table_slots.is_empty());
    }
}
