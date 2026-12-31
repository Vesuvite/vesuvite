use crate::scan::Counts;
use crate::spirv::{ModuleIndex, SpvScalar};
use vesuvite_gpu_abi::push_plan::StagePlan;
use vesuvite_shader::{CompilerProvenance, HwStage, ShaderInterface};
use vesuvite_shader::emit_spirv::{
    FormBase, LocalWaves, PsQuads, SpirvForm, SpirvMeshInfo, SpirvOptions, SpirvShader,
    SubgroupPinStages, Substitution, TranslatedSpirv,
};
use vesuvite_shader::gfx10::Encoding;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

pub const PARITY_SCHEMA_VERSION: &str = "vesuvite-corpus-parity/v1";
pub const PARITY_BASELINE_SCHEMA_VERSION: &str = "vesuvite-corpus-parity-baseline/v1";
pub const LIVE_SCHEMA_VERSION: &str = "vesuvite-corpus-live/v1";
pub const FAULT_LEDGER_SCHEMA_VERSION: &str = "vesuvite-corpus-faults/v1";
pub const PARITY_SCANNER_ID: &str = "parity-opswitch-v2";
pub const PARITY_WAVES: [u32; 2] = [32, 64];
pub const PARITY_MODE_PARTIAL: &str = "partial_check";

/// The options every translation of the gate starts from: the compiler makes modules for records only.
pub fn base_options() -> SpirvOptions {
    SpirvOptions { interface: Some(ShaderInterface::Records { k_high: 0 }), ..SpirvOptions::default() }
}

// Every non-test VSV_* env var read by crates/vesuvite-shader (vesuvite_shader::SWITCHES plus the spirv_val backend selectors).
pub const FORBIDDEN_PARITY_ENV_VARS: &[&str] = &[
    "VSV_LOOP_REPORT",
    "VSV_SHADER_LOOP_LIMIT",
    "VSV_SPIRV_VAL_CLI",
    "VSV_VALIDATE_SPIRV",
];

pub fn check_parity_env() -> Result<(), Vec<(String, String)>> {
    check_parity_env_with(|name| std::env::var_os(name).map(|v| v.to_string_lossy().into_owned()))
}

pub fn check_parity_env_with<F>(get: F) -> Result<(), Vec<(String, String)>>
where
    F: Fn(&str) -> Option<String>,
{
    let mut active = Vec::new();
    for &name in FORBIDDEN_PARITY_ENV_VARS {
        if let Some(val) = get(name)
            && !val.is_empty()
        {
            active.push((name.to_string(), val));
        }
    }
    if active.is_empty() { Ok(()) } else { Err(active) }
}

pub fn format_hex64(v: u64) -> String {
    format!("{v:016x}")
}

pub fn parse_hex64_strict(s: &str) -> Result<u64, String> {
    if s.len() != 16 || !s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err(format!("expected 16 lowercase hex chars, got {s:?}"));
    }
    u64::from_str_radix(s, 16).map_err(|e| format!("invalid hex64 {s:?}: {e}"))
}

/// Parses a comma-separated list of distinct 16-hex ids for `flag` (`--only` or `--only-blake3`).
pub fn parse_hash_list(flag: &str, raw: &str) -> Result<Vec<u64>, String> {
    if raw.trim().is_empty() {
        return Err(format!("{flag} must not be empty"));
    }
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for token in raw.split(',') {
        let trimmed = token.trim();
        if trimmed.is_empty() {
            return Err(format!("{flag} contains empty hash entry in {raw:?}"));
        }
        if trimmed.len() != 16 || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("{flag} hash must be exactly 16 hex digits, got {trimmed:?}"));
        }
        let val = u64::from_str_radix(trimmed, 16)
            .map_err(|e| format!("{flag} invalid hex hash {trimmed:?}: {e}"))?;
        if !seen.insert(val) {
            return Err(format!("{flag} contains duplicate hash {}", format_hex64(val)));
        }
        out.push(val);
    }
    Ok(out)
}

/// The one partial-run selector; every consumer asks `is_partial()` and nothing else.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PartialSelection {
    pub limit: Option<usize>,
    /// 16-hex ids matched against `title_be` or the embedded `digest_le`.
    pub only: Vec<u64>,
    /// 16-hex ids matched against `title_be` (BLAKE3 of the container) only, never `digest_le`.
    pub only_blake3: Vec<u64>,
}

impl PartialSelection {
    pub fn validate(&self, capture: bool) -> Result<(), String> {
        if capture && self.is_partial() {
            return Err(
                "--capture-parity cannot be combined with --limit, --only or --only-blake3 (partial runs cannot capture baselines)"
                    .to_string(),
            );
        }
        if self.limit == Some(0) {
            return Err("--limit must be >= 1 in parity mode".to_string());
        }
        if !self.only.is_empty() && !self.only_blake3.is_empty() {
            return Err("--only and --only-blake3 cannot be combined".to_string());
        }
        Ok(())
    }

    pub fn is_partial(&self) -> bool {
        self.limit.is_some() || !self.only.is_empty() || !self.only_blake3.is_empty()
    }
}

pub fn parse_compiler(raw: &str) -> Result<CompilerProvenance, String> {
    match raw {
        "v2" => Ok(CompilerProvenance::V2),
        other => Err(format!("--compiler only accepts v2 (v1 has been retired), got {other:?}")),
    }
}

pub const fn compiler_label(compiler: CompilerProvenance) -> &'static str {
    match compiler {
        CompilerProvenance::V2 => "v2",
    }
}

pub mod serde_compiler {
    use super::{compiler_label, parse_compiler};
    use vesuvite_shader::CompilerProvenance;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &CompilerProvenance, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(compiler_label(*v))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<CompilerProvenance, D::Error> {
        let text = String::deserialize(d)?;
        parse_compiler(&text).map_err(serde::de::Error::custom)
    }
}

pub fn stage_name(stage: HwStage) -> &'static str {
    match stage {
        HwStage::Ls => "Ls",
        HwStage::Hs => "Hs",
        HwStage::Es => "Es",
        HwStage::Gs => "Gs",
        HwStage::Vs => "Vs",
        HwStage::Ps => "Ps",
        HwStage::Ms => "Ms",
        HwStage::Cs => "Cs",
    }
}

pub fn parse_stage(s: &str) -> Option<HwStage> {
    match s {
        "Ls" => Some(HwStage::Ls),
        "Hs" => Some(HwStage::Hs),
        "Es" => Some(HwStage::Es),
        "Gs" => Some(HwStage::Gs),
        "Vs" => Some(HwStage::Vs),
        "Ps" => Some(HwStage::Ps),
        "Ms" => Some(HwStage::Ms),
        "Cs" => Some(HwStage::Cs),
        _ => None,
    }
}

pub fn stage_replace_name(stage: HwStage) -> Option<&'static str> {
    match stage {
        HwStage::Vs => Some("vertex"),
        HwStage::Ps => Some("pixel"),
        HwStage::Cs => Some("compute"),
        HwStage::Ms => Some("mesh"),
        HwStage::Ls | HwStage::Hs | HwStage::Es | HwStage::Gs => None,
    }
}

pub fn parse_replace_stage(s: &str) -> Option<HwStage> {
    match s {
        "vertex" => Some(HwStage::Vs),
        "pixel" => Some(HwStage::Ps),
        "compute" => Some(HwStage::Cs),
        "mesh" => Some(HwStage::Ms),
        _ => None,
    }
}

pub const fn encoding_ord(enc: Encoding) -> u8 {
    match enc {
        Encoding::Sop2 => 0,
        Encoding::Sopk => 1,
        Encoding::Sop1 => 2,
        Encoding::Sopc => 3,
        Encoding::Sopp => 4,
        Encoding::Smem => 5,
        Encoding::Vop2 => 6,
        Encoding::Vop1 => 7,
        Encoding::Vopc => 8,
        Encoding::Vop3 => 9,
        Encoding::Vop3p => 10,
        Encoding::Vintrp => 11,
        Encoding::Ds => 12,
        Encoding::Mubuf => 13,
        Encoding::Mtbuf => 14,
        Encoding::Mimg => 15,
        Encoding::Exp => 16,
        Encoding::Flat => 17,
        Encoding::Global => 18,
        Encoding::Scratch => 19,
    }
}

pub const fn encoding_name(enc: Encoding) -> &'static str {
    match enc {
        Encoding::Sop2 => "Sop2",
        Encoding::Sopk => "Sopk",
        Encoding::Sop1 => "Sop1",
        Encoding::Sopc => "Sopc",
        Encoding::Sopp => "Sopp",
        Encoding::Smem => "Smem",
        Encoding::Vop2 => "Vop2",
        Encoding::Vop1 => "Vop1",
        Encoding::Vopc => "Vopc",
        Encoding::Vop3 => "Vop3",
        Encoding::Vop3p => "Vop3p",
        Encoding::Vintrp => "Vintrp",
        Encoding::Ds => "Ds",
        Encoding::Mubuf => "Mubuf",
        Encoding::Mtbuf => "Mtbuf",
        Encoding::Mimg => "Mimg",
        Encoding::Exp => "Exp",
        Encoding::Flat => "Flat",
        Encoding::Global => "Global",
        Encoding::Scratch => "Scratch",
    }
}

pub fn parse_encoding(s: &str) -> Option<Encoding> {
    match s {
        "Sop2" => Some(Encoding::Sop2),
        "Sopk" => Some(Encoding::Sopk),
        "Sop1" => Some(Encoding::Sop1),
        "Sopc" => Some(Encoding::Sopc),
        "Sopp" => Some(Encoding::Sopp),
        "Smem" => Some(Encoding::Smem),
        "Vop2" => Some(Encoding::Vop2),
        "Vop1" => Some(Encoding::Vop1),
        "Vopc" => Some(Encoding::Vopc),
        "Vop3" => Some(Encoding::Vop3),
        "Vop3p" => Some(Encoding::Vop3p),
        "Vintrp" => Some(Encoding::Vintrp),
        "Ds" => Some(Encoding::Ds),
        "Mubuf" => Some(Encoding::Mubuf),
        "Mtbuf" => Some(Encoding::Mtbuf),
        "Mimg" => Some(Encoding::Mimg),
        "Exp" => Some(Encoding::Exp),
        "Flat" => Some(Encoding::Flat),
        "Global" => Some(Encoding::Global),
        "Scratch" => Some(Encoding::Scratch),
        _ => None,
    }
}

pub fn format_words_le_hex(words: &[u32]) -> String {
    let mut out = String::with_capacity(words.len().saturating_mul(9));
    for (i, &w) in words.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        use std::fmt::Write as _;
        let _ = write!(out, "{w:08x}");
    }
    out
}

pub mod serde_hex64 {
    use super::{format_hex64, parse_hex64_strict};
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &u64, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&format_hex64(*v))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<u64, D::Error> {
        let text = String::deserialize(d)?;
        parse_hex64_strict(&text).map_err(serde::de::Error::custom)
    }
}

pub mod serde_opt_hex64 {
    use super::{format_hex64, parse_hex64_strict};
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &Option<u64>, s: S) -> Result<S::Ok, S::Error> {
        match v {
            Some(val) => s.serialize_some(&format_hex64(*val)),
            None => s.serialize_none(),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<u64>, D::Error> {
        let text = Option::<String>::deserialize(d)?;
        text.map(|t| parse_hex64_strict(&t).map_err(serde::de::Error::custom)).transpose()
    }
}

pub mod serde_hw_stage {
    use super::{parse_stage, stage_name};
    use vesuvite_shader::HwStage;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &HwStage, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(stage_name(*v))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<HwStage, D::Error> {
        let text = String::deserialize(d)?;
        parse_stage(&text).ok_or_else(|| serde::de::Error::custom(format!("unknown stage {text:?}")))
    }
}

pub mod serde_opt_hw_stage {
    use super::{parse_stage, stage_name};
    use vesuvite_shader::HwStage;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &Option<HwStage>, s: S) -> Result<S::Ok, S::Error> {
        match v {
            Some(st) => s.serialize_some(stage_name(*st)),
            None => s.serialize_none(),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<HwStage>, D::Error> {
        let text = Option::<String>::deserialize(d)?;
        text.map(|t| parse_stage(&t).ok_or_else(|| serde::de::Error::custom(format!("unknown stage {t:?}"))))
            .transpose()
    }
}

pub mod serde_hw_stage_vec {
    use super::{parse_stage, stage_name};
    use vesuvite_shader::HwStage;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(v: &[HwStage], s: S) -> Result<S::Ok, S::Error> {
        let names: Vec<&str> = v.iter().map(|&st| stage_name(st)).collect();
        names.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<HwStage>, D::Error> {
        let names = Vec::<String>::deserialize(d)?;
        names
            .into_iter()
            .map(|t| parse_stage(&t).ok_or_else(|| serde::de::Error::custom(format!("unknown stage {t:?}"))))
            .collect()
    }
}

pub mod serde_encoding {
    use super::{encoding_name, parse_encoding};
    use vesuvite_shader::gfx10::Encoding;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &Encoding, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(encoding_name(*v))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Encoding, D::Error> {
        let text = String::deserialize(d)?;
        parse_encoding(&text).ok_or_else(|| serde::de::Error::custom(format!("unknown encoding {text:?}")))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ShaderId {
    #[serde(with = "serde_hex64")]
    pub title_be: u64,
    #[serde(with = "serde_hex64")]
    pub digest_le: u64,
}

impl ShaderId {
    pub fn from_container_bytes(container: &[u8]) -> Result<Self, String> {
        if container.len() < 12 {
            return Err(format!("container too short for header digest: {} bytes", container.len()));
        }
        let digest_le = u64::from_le_bytes(container[4..12].try_into().expect("8 bytes"));
        let hash = blake3::hash(container);
        let title_be = u64::from_be_bytes(hash.as_bytes()[..8].try_into().expect("8 bytes"));
        Ok(Self { title_be, digest_le })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ModuleKey {
    pub id: ShaderId,
    pub wave: u32,
}

impl ModuleKey {
    pub fn canonical_key(&self) -> String {
        mod_key(self.id.title_be, self.wave)
    }
}

pub fn mod_key(title_be: u64, wave: u32) -> String {
    format!("mod:{title_be:016x}:w{wave}")
}

pub fn native_key(title_be: u64) -> String {
    format!("native:{title_be:016x}")
}

pub fn repl_abi_key(variant: &str, title_be: u64, stage: HwStage) -> String {
    format!("repl_abi:{variant}:{title_be:016x}:{}", stage_name(stage))
}

pub fn repl_cmp_key(variant: &str, title_be: u64, stage: HwStage, wave: u32) -> String {
    format!("repl_cmp:{variant}:{title_be:016x}:{}:w{wave}", stage_name(stage))
}

pub fn repl_feat_key(variant: &str, title_be: u64, stage: HwStage) -> String {
    format!("repl:{variant}:{title_be:016x}:{}", stage_name(stage))
}

pub fn live_key(title_be: u64, wave: u32) -> String {
    format!("live:{title_be:016x}:w{wave}")
}

pub fn f76_key(title_be: u64) -> String {
    format!("f76:{title_be:016x}")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccessKind {
    Sampled,
    StorageRead,
    StorageWrite,
    StorageAtomic,
    Query,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SubgroupOps {
    pub basic: bool,
    pub vote: bool,
    pub arithmetic: bool,
    pub ballot: bool,
    pub shuffle: bool,
    pub shuffle_relative: bool,
    pub quad: bool,
    pub clustered: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FeatureProfile {
    pub id: String,
    pub kind: String,
    pub host_wave: u32,
    pub target_spirv_env: String,
    pub geometry_shader: bool,
    pub tessellation_point_size: bool,
    pub geometry_point_size: bool,
    pub shader_int64: bool,
    pub shader_int16: bool,
    pub shader_int8: bool,
    pub shader_float16: bool,
    pub shader_float64: bool,
    pub shader_image_gather_extended: bool,
    pub shader_storage_image_multisample: bool,
    pub shader_uniform_buffer_array_dynamic_indexing: bool,
    pub shader_sampled_image_array_dynamic_indexing: bool,
    pub shader_storage_buffer_array_dynamic_indexing: bool,
    pub shader_storage_image_array_dynamic_indexing: bool,
    pub shader_clip_distance: bool,
    pub shader_cull_distance: bool,
    pub image_cube_array: bool,
    pub sample_rate_shading: bool,
    pub shader_resource_min_lod: bool,
    pub shader_storage_image_extended_formats: bool,
    pub interpolation_function: bool,
    pub storage_buffer_16bit: bool,
    pub uniform_and_storage_buffer_16bit: bool,
    pub storage_buffer_8bit: bool,
    pub uniform_and_storage_buffer_8bit: bool,
    pub multi_viewport: bool,
    pub shader_output_layer: bool,
    pub shader_output_viewport_index: bool,
    pub shader_draw_parameters: bool,
    pub shader_signed_zero_inf_nan_preserve_float32: bool,
    pub shader_rounding_mode_rte_float32: bool,
    pub shader_buffer_int64_atomics: bool,
    pub shader_shared_int64_atomics: bool,
    pub shader_image_int64_atomics: bool,
    pub storage_image_read_without_format: bool,
    pub storage_image_write_without_format: bool,
    #[serde(with = "serde_hw_stage_vec")]
    pub subgroup_stages: Vec<HwStage>,
    pub subgroup_ops: SubgroupOps,
    pub subgroup_size_control: bool,
    pub compute_full_subgroups: bool,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub max_compute_workgroup_subgroups: u32,
    #[serde(with = "serde_hw_stage_vec")]
    pub required_subgroup_size_stages: Vec<HwStage>,
    pub descriptor_indexing: bool,
    pub runtime_descriptor_array: bool,
    pub shader_uniform_texel_buffer_array_dynamic_indexing: bool,
    pub shader_storage_texel_buffer_array_dynamic_indexing: bool,
    pub shader_uniform_buffer_array_non_uniform_indexing: bool,
    pub shader_sampled_image_array_non_uniform_indexing: bool,
    pub shader_storage_buffer_array_non_uniform_indexing: bool,
    pub shader_storage_image_array_non_uniform_indexing: bool,
    pub shader_uniform_texel_buffer_array_non_uniform_indexing: bool,
    pub shader_storage_texel_buffer_array_non_uniform_indexing: bool,
    pub vulkan_memory_model: bool,
    pub vulkan_memory_model_device_scope: bool,
    pub buffer_device_address: bool,
    pub maintenance4: bool,
    pub ray_query: bool,
    pub mesh_shader: bool,
    pub fragment_shader_barycentric: bool,
    pub fragment_shader_pixel_interlock: bool,
    pub fragment_shader_sample_interlock: bool,
    pub shader_demote_to_helper_invocation: bool,
    pub shader_stencil_export: bool,
    pub shader_maximal_reconvergence: bool,
    #[serde(default)]
    pub shader_quad_control: bool,
    pub shader_subgroup_uniform_control_flow: bool,
    #[serde(default)]
    pub compute_derivative_group_quads: bool,
    #[serde(default)]
    pub compute_derivative_group_linear: bool,
}

impl FeatureProfile {
    pub fn pinnable_subgroup_stages(&self) -> SubgroupPinStages {
        let mut mask = SubgroupPinStages::NONE;
        for &stage in &self.required_subgroup_size_stages {
            mask = mask.with(stage);
        }
        mask
    }

    pub fn supports_subgroup_stage(&self, stage: HwStage) -> bool {
        self.subgroup_stages.contains(&stage)
    }

    pub fn allows_required_subgroup_stage(&self, stage: HwStage) -> bool {
        self.required_subgroup_size_stages.contains(&stage)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.shader_quad_control && !self.shader_maximal_reconvergence {
            return Err(format!(
                "profile {:?}: shader_quad_control=true requires shader_maximal_reconvergence=true",
                self.id
            ));
        }
        Ok(())
    }

    pub fn spirv_options(&self) -> SpirvOptions {
        let max_compute_invocations = self
            .max_compute_workgroup_subgroups
            .saturating_mul(self.host_wave.max(self.max_subgroup_size));
        let mesh_full_subgroups = self.compute_full_subgroups
            && self.mesh_shader
            && self.allows_required_subgroup_stage(HwStage::Ms);
        let compute_shared_bytes = 48 * 1024;
        let mesh_shared_bytes = if self.mesh_shader { 28 * 1024 } else { 0 };
        SpirvOptions {
            heap_image_dims: true,
            maximal_reconvergence: self.shader_maximal_reconvergence,
            quad_control: self.shader_quad_control && self.shader_maximal_reconvergence,
            subgroup_uniform_cf: self.shader_subgroup_uniform_control_flow,
            compute_derivative_group_quads: self.compute_derivative_group_quads,
            compute_derivative_group_linear: self.compute_derivative_group_linear,
            pinnable_subgroup_stages: Some(self.pinnable_subgroup_stages()),
            pin32_stages: Some(self.pin_stages(32)),
            pin64_stages: Some(self.pin_stages(64)),
            compute: vesuvite_shader::ComputeLimits::stage_limits(
                self.compute_full_subgroups,
                compute_shared_bytes,
                max_compute_invocations,
                max_compute_invocations,
                mesh_full_subgroups,
                mesh_shared_bytes,
                vesuvite_shader::ComputeLimits::CORE_WG_X,
                vesuvite_shader::ComputeLimits::CORE_INVOCATIONS,
            ),
            ..base_options()
        }
    }

    pub fn spirv_options_with_overrides(&self, overrides: ProfileOverrides) -> SpirvOptions {
        overrides.apply(self.spirv_options())
    }

    /// Stages pinnable to `size` lanes: the vendor's required-size stages, only inside the device's size range.
    pub fn pin_stages(&self, size: u32) -> SubgroupPinStages {
        let in_range = self.min_subgroup_size != 0
            && (self.min_subgroup_size..=self.max_subgroup_size).contains(&size);
        if self.subgroup_size_control && in_range {
            self.pinnable_subgroup_stages()
        } else {
            SubgroupPinStages::NONE
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum CliProfile {
    P00,
    #[default]
    P07,
    P0f,
    P37,
    P3f,
}

impl CliProfile {
    pub fn parse(flag: &str, raw: &str) -> Result<Self, String> {
        match raw {
            "00" => Ok(Self::P00),
            "07" => Ok(Self::P07),
            "0f" => Ok(Self::P0f),
            "37" => Ok(Self::P37),
            "3f" => Ok(Self::P3f),
            other => Err(format!("{flag} takes 00, 07, 0f, 37, or 3f, got {other:?}")),
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::P00 => "00",
            Self::P07 => "07",
            Self::P0f => "0f",
            Self::P37 => "37",
            Self::P3f => "3f",
        }
    }

    pub const fn uses_parity_base(self) -> bool {
        !matches!(self, Self::P00)
    }

    pub const fn is_bare(self) -> bool {
        matches!(self, Self::P00)
    }

    pub const fn expected_bits(self) -> u8 {
        match self {
            Self::P00 => 0x00,
            Self::P07 => 0x07,
            Self::P0f => 0x0f,
            Self::P37 => 0x37,
            Self::P3f => 0x3f,
        }
    }
}

/// Float-profile bits a CLI profile layers over the feature profile's derived options; never serialized.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ProfileOverrides {
    pub native_half: bool,
    pub ftz32: bool,
    pub preserve32: bool,
    pub float_controls_32_only: bool,
    pub host_isa_rdna2_aco: bool,
    pub driver_floats: vesuvite_shader::DriverFloats,
}

impl ProfileOverrides {
    pub const fn with_driver_floats(self, driver_floats: vesuvite_shader::DriverFloats) -> Self {
        Self { driver_floats, ..self }
    }

    pub const fn from_cli(profile: CliProfile, host_isa_rdna2_aco: bool) -> Self {
        let (native_half, f32_controls) = match profile {
            CliProfile::P00 | CliProfile::P07 => (false, false),
            CliProfile::P0f => (true, false),
            CliProfile::P37 => (false, true),
            CliProfile::P3f => (true, true),
        };
        Self {
            native_half,
            ftz32: f32_controls,
            preserve32: f32_controls,
            float_controls_32_only: f32_controls,
            host_isa_rdna2_aco,
            driver_floats: vesuvite_shader::DriverFloats::NONE,
        }
    }

    pub fn apply(self, opts: SpirvOptions) -> SpirvOptions {
        SpirvOptions {
            native_half: opts.native_half || self.native_half,
            ftz32: opts.ftz32 || self.ftz32,
            preserve32: opts.preserve32 || self.preserve32,
            float_controls_32_only: opts.float_controls_32_only || self.float_controls_32_only,
            host_isa_rdna2_aco: opts.host_isa_rdna2_aco || self.host_isa_rdna2_aco,
            driver_floats: self.driver_floats,
            ..opts
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CorpusExpectation {
    pub sha256: String,
    pub byte_len: u64,
    pub unique_shaders: u64,
    pub stage_counts: BTreeMap<String, u64>,
    pub console_wave32: u64,
    pub console_wave64: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplacementVariantSpec {
    pub name: String,
    #[serde(default)]
    pub allow_nested_wide: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PinnedReplacementKey {
    #[serde(with = "serde_hex64")]
    pub title_be: u64,
    #[serde(with = "serde_hw_stage")]
    pub stage: HwStage,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PinnedReplacement {
    #[serde(with = "serde_hex64")]
    pub title_be: u64,
    #[serde(with = "serde_hw_stage")]
    pub stage: HwStage,
    pub expect_views: bool,
    pub expect_interface: bool,
    #[serde(default)]
    pub is_rt_refusal: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplacementPolicy {
    pub expected_active_count: usize,
    pub allowed_variants: Vec<ReplacementVariantSpec>,
    pub pinned_active: Vec<PinnedReplacement>,
}

impl ReplacementPolicy {
    pub fn rt_refusal_keys(&self) -> Vec<PinnedReplacementKey> {
        self.pinned_active
            .iter()
            .filter(|p| p.is_rt_refusal)
            .map(|p| PinnedReplacementKey { title_be: p.title_be, stage: p.stage })
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParityBaselineConfig {
    pub schema: String,
    pub corpus: CorpusExpectation,
    pub profiles: Vec<FeatureProfile>,
    pub replacements: ReplacementPolicy,
}

impl ParityBaselineConfig {
    pub fn profile_for_wave(&self, wave: u32) -> Option<&FeatureProfile> {
        self.profiles.iter().find(|p| p.host_wave == wave)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Counts6 {
    pub expected: u64,
    pub executed: u64,
    pub compared: u64,
    pub refused: u64,
    pub faulted: u64,
    pub skipped: u64,
}

impl Counts6 {
    pub const fn balanced(&self) -> bool {
        self.executed == self.compared + self.refused + self.faulted
            && self.expected == self.executed + self.skipped
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GateId {
    G1Descriptors,
    G2Features,
    G3Decoder,
    G4Live,
    G5Budgets,
    G6Ledger,
    G7Accounting,
}

impl GateId {
    pub const ALL: [Self; 7] = [
        Self::G1Descriptors,
        Self::G2Features,
        Self::G3Decoder,
        Self::G4Live,
        Self::G5Budgets,
        Self::G6Ledger,
        Self::G7Accounting,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::G1Descriptors => "g1_descriptors",
            Self::G2Features => "g2_features",
            Self::G3Decoder => "g3_decoder",
            Self::G4Live => "g4_live",
            Self::G5Budgets => "g5_budgets",
            Self::G6Ledger => "g6_ledger",
            Self::G7Accounting => "g7_accounting",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GateStatus {
    Pass,
    Fail,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Error,
    Warning,
    Info,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Issue {
    pub gate: GateId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sub_gate: Option<String>,
    pub code: String,
    pub severity: Severity,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none", with = "serde_opt_hex64")]
    pub title_be: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none", with = "serde_opt_hex64")]
    pub digest_le: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wave: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none", with = "serde_opt_hw_stage")]
    pub stage: Option<HwStage>,
    pub message: String,
}

impl Issue {
    pub fn error(gate: GateId, code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            gate,
            sub_gate: None,
            code: code.into(),
            severity: Severity::Error,
            key: None,
            title_be: None,
            digest_le: None,
            wave: None,
            stage: None,
            message: message.into(),
        }
    }

    pub fn for_module(
        gate: GateId,
        code: impl Into<String>,
        key: ModuleKey,
        stage: Option<HwStage>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            gate,
            sub_gate: None,
            code: code.into(),
            severity: Severity::Error,
            key: Some(key.canonical_key()),
            title_be: Some(key.id.title_be),
            digest_le: Some(key.id.digest_le),
            wave: Some(key.wave),
            stage,
            message: message.into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubGateReport {
    pub name: String,
    pub status: GateStatus,
    pub counts: Counts6,
    pub violations: u64,
    pub known_refused: u64,
    #[serde(default)]
    pub known_exclusions: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skipped_keys: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metrics: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GateReport {
    pub gate: GateId,
    pub status: GateStatus,
    pub counts: Counts6,
    pub violations: u64,
    pub known_refused: u64,
    #[serde(default)]
    pub known_exclusions: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skipped_keys: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sub_gates: Vec<SubGateReport>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metrics: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidatorAudit {
    pub wave: u32,
    pub target_env: String,
    pub backend: String,
    pub emitted: u64,
    pub in_process_delta: u64,
    pub cli_fallback_delta: u64,
    pub cli_explicit_delta: u64,
    pub failures: u64,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartialFilter {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub only: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub only_blake3: Vec<String>,
    pub total_corpus_shaders: u64,
    pub selected_shaders: u64,
}

pub fn format_partial_banner(filter: &PartialFilter) -> String {
    let limit_s = filter.limit.map_or_else(|| "none".to_string(), |n| n.to_string());
    let list = |ids: &[String]| if ids.is_empty() { "none".to_string() } else { ids.join(",") };
    let only_s = list(&filter.only);
    let blake3_s = list(&filter.only_blake3);
    format!(
        "NON-CERTIFYING PARTIAL PARITY RUN (limit={limit_s} only={only_s} only_blake3={blake3_s} selected={}/{}) — NOT A FULL-CORPUS STAMP",
        filter.selected_shaders, filter.total_corpus_shaders
    )
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParityReport {
    pub schema: String,
    pub mode: String,
    #[serde(default = "default_true")]
    pub certifying: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partial_filter: Option<PartialFilter>,
    #[serde(default, with = "serde_compiler")]
    pub compiler: CompilerProvenance,
    pub status: GateStatus,
    pub corpus_path: String,
    pub corpus_sha256: String,
    pub corpus_bytes: u64,
    pub profile_ids: BTreeMap<u32, String>,
    pub overall: Counts6,
    pub overall_violations: u64,
    pub overall_known_refused: u64,
    pub validator_audit: Vec<ValidatorAudit>,
    pub gates: Vec<GateReport>,
    pub issues: Vec<Issue>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub runtime_obligations: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NumericClass {
    Float,
    Uint,
    Sint,
}

impl NumericClass {
    pub const fn from_spv_scalar(scalar: SpvScalar) -> (Self, u32) {
        match scalar {
            SpvScalar::Float(w) => (Self::Float, w),
            SpvScalar::Uint(w) => (Self::Uint, w),
            SpvScalar::Sint(w) => (Self::Sint, w),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ViewTuple {
    pub dim: u32,
    pub depth: u32,
    pub arrayed: bool,
    pub multisampled: bool,
    pub sampled_role: u32,
    pub numeric_class: NumericClass,
    pub width: u32,
    pub format: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaterializedKind {
    /// The slot of a view's twin, which shows its halves as integers.
    HalfView,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum OriginClass {
    Sentinel,
    Const { slot: u32 },
    Materialized { base_slot: u8, base_entry: u32, mat_kind: MaterializedKind },
    TableFixed { slot: u8, entry: u32 },
    DynamicOrUnknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DescriptorUse {
    pub inst_offset: usize,
    pub opcode: u16,
    pub set: u32,
    pub binding: u32,
    pub access_kind: AccessKind,
    pub is_depth_compare: bool,
    pub view: Option<ViewTuple>,
    pub index_id: Option<u32>,
    pub origin: OriginClass,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewMap {
    pub uses: Vec<DescriptorUse>,
    /// Queries for the extents of a view the program finds by a record.
    #[serde(default)]
    pub record_size_queries: u32,
    pub set0_bindings: BTreeSet<u32>,
    pub static_sampler_sets: BTreeMap<u32, BTreeSet<u32>>,
    pub push_constant_size: Option<u32>,
    pub image_views_by_binding: BTreeMap<u32, BTreeSet<ViewTuple>>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DescriptorInspectResult {
    pub view_map: ViewMap,
    pub issues: Vec<Issue>,
    pub distinct_table_cross_type_pairs: u64,
}

pub struct BorrowedModule<'a> {
    pub key: ModuleKey,
    pub stage: HwStage,
    pub profile: &'a FeatureProfile,
    pub options: &'a SpirvOptions,
    pub shader: &'a SpirvShader,
    pub index: &'a ModuleIndex<'a>,
    pub is_replacement: bool,
}

pub trait ModuleInspector: Sync {
    fn inspect_descriptor(&self, m: &BorrowedModule<'_>) -> DescriptorInspectResult;
    fn inspect_features(&self, m: &BorrowedModule<'_>) -> Vec<Issue>;
    fn scan_parity(&self, words: &[u32], _index: &ModuleIndex<'_>) -> Result<Counts, String> {
        crate::scan::scan(words)
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct NoopInspector;

impl ModuleInspector for NoopInspector {
    fn inspect_descriptor(&self, _m: &BorrowedModule<'_>) -> DescriptorInspectResult {
        DescriptorInspectResult::default()
    }

    fn inspect_features(&self, _m: &BorrowedModule<'_>) -> Vec<Issue> {
        Vec::new()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FallbackKind {
    PsQuadsFellBack { reason: String },
    SubstitutionFailed { reason: String },
}

pub fn check_fallbacks(translated: &TranslatedSpirv) -> Vec<FallbackKind> {
    let mut fallbacks = Vec::new();
    if let PsQuads::FellBack(ref err) = translated.ps_quads {
        fallbacks.push(FallbackKind::PsQuadsFellBack { reason: err.to_string() });
    }
    if let Substitution::Failed(ref err) = translated.substitution {
        fallbacks.push(FallbackKind::SubstitutionFailed { reason: err.to_string() });
    }
    fallbacks
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormSummary {
    pub base: &'static str,
    pub local_waves_proven: bool,
    pub lane_pairs: bool,
    pub wave_wide: bool,
    pub console_branches: bool,
    pub stall_guard_off: bool,
}

impl From<SpirvForm> for FormSummary {
    fn from(f: SpirvForm) -> Self {
        let base = match f.base {
            FormBase::Plain => "plain",
            FormBase::WithoutEarlyOuts => "without_early_outs",
            FormBase::WithoutSkips => "without_skips",
            FormBase::WithoutSkipsDeep => "without_skips_deep",
            FormBase::Widened => "widened",
            FormBase::UnifiedEarlyOuts => "unified_early_outs",
        };
        Self {
            base,
            local_waves_proven: f.local == LocalWaves::Proven,
            lane_pairs: f.lane_pairs,
            wave_wide: f.wave_wide,
            console_branches: f.console_branches,
            stall_guard_off: f.stall_guard_off,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModuleFacts {
    pub compiler: CompilerProvenance,
    pub stage: HwStage,
    pub word_count: u32,
    pub dead_latches: u32,
    pub counts: Counts,
    pub form: SpirvForm,
    pub workgroup_size: Option<[u32; 3]>,
    pub required_subgroup_size: Option<u32>,
    pub mesh_info: Option<SpirvMeshInfo>,
    pub static_sampler_count: usize,
    pub half_views: Vec<(u8, u32)>,
    pub push_plan: Option<StagePlan>,
    pub view_map: ViewMap,
    pub distinct_table_cross_type_pairs: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RefusalInfo {
    pub profile_id: String,
    pub variant: String,
    pub reason: String,
    pub offset: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FaultKind {
    NotDxbc,
    Malformed,
    Isa,
    Panic,
    SpirvWalk,
    SpirvValidateInproc,
    SpirvValTool,
    Fallback,
    WorkerLost,
    CompilerProvenance,
    V2Rejected,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FaultInfo {
    pub profile_id: String,
    pub kind: FaultKind,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    Emitted(Box<ModuleFacts>),
    Refused(RefusalInfo),
    Faulted(FaultInfo),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Observation {
    pub key: ModuleKey,
    pub stage: Option<HwStage>,
    pub outcome: Outcome,
    pub descriptor_issues: Vec<Issue>,
    pub feature_issues: Vec<Issue>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeMimgWitness {
    pub offset: u32,
    pub opcode: u16,
    pub name: String,
    pub words_le_hex: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CellKey {
    #[serde(with = "serde_encoding")]
    pub encoding: Encoding,
    pub opcode: u16,
    pub wave: u8,
    pub word_len: u8,
    pub literal_pos: Option<u8>,
    pub nsa_dwords: u8,
    pub modifiers: String,
}

impl Ord for CellKey {
    fn cmp(&self, other: &Self) -> Ordering {
        encoding_ord(self.encoding)
            .cmp(&encoding_ord(other.encoding))
            .then_with(|| self.opcode.cmp(&other.opcode))
            .then_with(|| self.wave.cmp(&other.wave))
            .then_with(|| self.word_len.cmp(&other.word_len))
            .then_with(|| self.literal_pos.cmp(&other.literal_pos))
            .then_with(|| self.nsa_dwords.cmp(&other.nsa_dwords))
            .then_with(|| self.modifiers.cmp(&other.modifiers))
    }
}

impl PartialOrd for CellKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CellWitness {
    pub key: CellKey,
    pub name: Option<String>,
    pub words: Vec<u32>,
    #[serde(with = "serde_hex64")]
    pub title_be: u64,
    #[serde(with = "serde_hex64")]
    pub digest_le: u64,
    pub byte_offset: u32,
    pub count: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IsaBaseline {
    pub programs: u64,
    pub occurrences: u64,
    pub unique_names: usize,
    pub encoding_name_pairs: usize,
    pub keys: BTreeSet<CellKey>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IsaCensus {
    pub programs: u64,
    pub occurrences: u64,
    pub console_prologue_insts: u64,
    pub console_prologue_programs: u64,
    pub unique_names: BTreeSet<String>,
    pub encoding_name_pairs: BTreeSet<(u8, String)>,
    pub witnesses: BTreeMap<CellKey, CellWitness>,
    pub f76_mimg_witnesses: BTreeMap<u64, (HwStage, Vec<NativeMimgWitness>)>,
    pub issues: Vec<Issue>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplacementView {
    pub k: u8,
    pub slot: u8,
    pub dword: u32,
    pub positions: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplacementArtifact {
    pub variant: String,
    pub title_be: u64,
    pub stage: HwStage,
    pub path: PathBuf,
    pub raw_words: Vec<u32>,
    pub remapped_words: Vec<u32>,
    pub heap: bool,
    pub views: Vec<ReplacementView>,
    pub interface: Option<crate::replacements::Interface>,
    pub required_static_samplers: Vec<u32>,
    pub view_map: Option<ViewMap>,
    /// The same shader for records; the variants of the lists have none.
    pub records: Vec<crate::replacements::RecordsModule>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReplacementInventory {
    pub artifacts: Vec<ReplacementArtifact>,
    pub issues: Vec<Issue>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LiveTag {
    LivePsHeapDims,
    CorpusHeapDimsUntyped,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExpectedNonF13Refusal {
    pub variant: String,
    pub reason: String,
    pub offset: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LiveEntry {
    #[serde(with = "serde_hex64")]
    pub title_be: u64,
    #[serde(with = "serde_hw_stage")]
    pub stage: HwStage,
    pub tag: LiveTag,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_non_f13_refusal: Option<ExpectedNonF13Refusal>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LiveSet {
    pub schema: String,
    pub expected_total: usize,
    pub expected_live_ps: usize,
    pub entries: Vec<LiveEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RefusalLedgerEntry {
    #[serde(with = "serde_hex64")]
    pub title_be: u64,
    #[serde(with = "serde_hw_stage")]
    pub stage: HwStage,
    pub wave: u32,
    pub variant: String,
    pub reason: String,
    pub offset: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct F76LedgerEntry {
    #[serde(with = "serde_hex64")]
    pub title_be: u64,
    #[serde(with = "serde_hw_stage")]
    pub stage: HwStage,
    pub mimg: Vec<NativeMimgWitness>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FaultLedger {
    pub schema: String,
    pub refusals: Vec<RefusalLedgerEntry>,
    pub f76: Vec<F76LedgerEntry>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HotTag {
    None,
    Hot,
    Primary,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BudgetRow {
    #[serde(with = "serde_hex64")]
    pub title_be: u64,
    #[serde(with = "serde_hex64")]
    pub digest_le: u64,
    pub wave: u32,
    #[serde(with = "serde_hw_stage")]
    pub stage: HwStage,
    pub dead_latches: u32,
    pub words: u32,
    pub hot_tag: HotTag,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Budgets {
    pub scanner: String,
    pub w32_mesh_total_words: u64,
    pub rows: BTreeMap<(u64, u32), BudgetRow>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum TerminalOutcome {
    Compared,
    Refused { known: bool },
    Faulted,
    Skipped { reason: String },
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GatePlan {
    pub name: String,
    pub expected_keys: BTreeSet<String>,
    pub pinned_known_refusals: BTreeSet<String>,
    pub pinned_known_exclusions: BTreeSet<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Plan {
    pub overall: GatePlan,
    pub emitted_modules: BTreeSet<String>,
    pub g1_descriptors: GatePlan,
    pub g1_replacement_abi: GatePlan,
    pub g1_replacement_vs_native: GatePlan,
    pub g2_features: GatePlan,
    pub g3_decoder: GatePlan,
    pub g4_live: GatePlan,
    pub g5_budgets: GatePlan,
    pub g6_ledger: GatePlan,
}


const OP_CAPABILITY: u32 = 17;
const OP_TYPE_FLOAT: u32 = 22;
const OP_FUNCTION_CALL: u32 = 57;
const CAPABILITY_FLOAT64: u32 = 10;

/// Instruction counts and `Float64` declarations read straight off a SPIR-V word stream; a malformed tail ends the scan.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpirvScan {
    pub spirv_insns: u64,
    pub op_function_calls: u64,
    pub has_float64_cap: bool,
    pub has_float64_type: bool,
}

impl SpirvScan {
    pub fn of(words: &[u32]) -> Self {
        let mut scan = Self::default();
        let mut pos = 5;
        while let Some(&head) = words.get(pos) {
            let len = (head >> 16) as usize;
            if len == 0 || pos + len > words.len() {
                break;
            }
            scan.spirv_insns += 1;
            match (head & 0xffff, &words[pos + 1..pos + len]) {
                (OP_CAPABILITY, [CAPABILITY_FLOAT64, ..]) => scan.has_float64_cap = true,
                (OP_TYPE_FLOAT, [_, 64, ..]) => scan.has_float64_type = true,
                (OP_FUNCTION_CALL, _) => scan.op_function_calls += 1,
                _ => {}
            }
            pos += len;
        }
        scan
    }

    pub const fn float64_types_and_caps(&self) -> bool {
        self.has_float64_cap || self.has_float64_type
    }

    /// `Float64` declared by a module whose guest program has no `f64` instruction.
    pub const fn unexpected_float64(&self, guest_f64: bool) -> bool {
        self.float64_types_and_caps() && !guest_f64
    }

    /// SPIR-V instructions per decoded RDNA2 instruction; `None` without a decoded guest program.
    pub fn expansion(&self, guest: GuestScan) -> Option<f64> {
        (guest.rdna2_insns > 0).then(|| self.spirv_insns as f64 / guest.rdna2_insns as f64)
    }

    /// The expansion ratio of an in-scope module when it is above `EXPANSION_CEILING`.
    pub fn exceeds_expansion_ceiling(&self, guest: GuestScan) -> Option<f64> {
        self.expansion(guest).filter(|&x| guest.in_expansion_scope() && x > EXPANSION_CEILING)
    }
}

/// Fail-closed SPIR-V expansion ceiling for non-stub, non-BVH modules, pinned just above the measured full-corpus v2 max of 38.71x.
pub const EXPANSION_CEILING: f64 = 40.0;

/// Decoded RDNA2 instruction count and `f64` use of the guest code of one shader.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GuestScan {
    pub rdna2_insns: u64,
    pub uses_f64: bool,
    pub uses_bvh: bool,
}

/// Guest programs below this many decoded RDNA2 instructions are stubs and stay out of the expansion distribution.
pub const EXPANSION_MIN_RDNA2_INSNS: u64 = 200;

impl GuestScan {
    /// Counts the reachable instructions and flags any `f64` mnemonic (`v_add_f64`, `v_cvt_f64_i32`, `v_cvt_f32_f64`, ...) or `image_bvh*` ray intersection; undecodable code scans as empty.
    pub fn of(code: &[u8]) -> Self {
        let Ok(insts) = vesuvite_shader::gfx10::decode(code) else { return Self::default() };
        let uses_f64 = insts.iter().filter_map(|i| i.name()).any(|n| n.contains("_f64") || n.contains("f64_"));
        let uses_bvh = insts.iter().filter_map(|i| i.name()).any(|n| n.starts_with("image_bvh"));
        Self { rdna2_insns: insts.len() as u64, uses_f64, uses_bvh }
    }

    /// Non-stub, non-BVH shaders: the only ones whose `spirv_insns / rdna2_insns` ratio measures translator expansion.
    pub const fn in_expansion_scope(&self) -> bool {
        self.rdna2_insns >= EXPANSION_MIN_RDNA2_INSNS && !self.uses_bvh
    }

    /// Sum over every native program of a corpus container; an unreadable container scans as empty, so a `Float64` module from it still fails closed.
    pub fn of_container(container: &[u8]) -> Self {
        let Ok(parsed) = vesuvite_shader::Container::parse(container) else { return Self::default() };
        let Some(dxil) = parsed.part(vesuvite_shader::FourCC::DXIL) else { return Self::default() };
        let Ok(progs) = vesuvite_shader::native_programs(dxil.data) else { return Self::default() };
        progs.iter().map(|p| Self::of(&p.code)).fold(Self::default(), |a, b| Self {
            rdna2_insns: a.rdna2_insns + b.rdna2_insns,
            uses_f64: a.uses_f64 || b.uses_f64,
            uses_bvh: a.uses_bvh || b.uses_bvh,
        })
    }
}

pub const UNEXPECTED_FLOAT64_CODE: &str = "unexpected_float64";

pub fn unexpected_float64_issue(sub_gate: &str, key: ModuleKey, stage: Option<HwStage>) -> Issue {
    let mut issue = Issue::for_module(
        GateId::G2Features,
        UNEXPECTED_FLOAT64_CODE,
        key,
        stage,
        "SPIR-V declares OpCapability Float64 / OpTypeFloat 64 but the guest program has no f64 instruction",
    );
    issue.sub_gate = Some(sub_gate.to_string());
    issue
}

pub const EXPANSION_CEILING_CODE: &str = "expansion_ceiling_exceeded";

pub fn expansion_ceiling_issue(sub_gate: &str, key: ModuleKey, stage: Option<HwStage>, ratio: f64, spirv_insns: u64, rdna2_insns: u64) -> Issue {
    let mut issue = Issue::for_module(
        GateId::G2Features,
        EXPANSION_CEILING_CODE,
        key,
        stage,
        format!("SPIR-V expansion {ratio:.2}x ({spirv_insns} SPIR-V / {rdna2_insns} RDNA2 insns) exceeds the {EXPANSION_CEILING:.0}x ceiling"),
    );
    issue.sub_gate = Some(sub_gate.to_string());
    issue
}

#[derive(Debug, Clone, Copy)]
struct AuditRow {
    spirv_insns: u64,
    op_function_calls: u64,
    float64: bool,
    unexpected_float64: bool,
    rdna2_insns: u64,
    expansion: Option<f64>,
    over_ceiling: bool,
}

const EXPANSION_TOP_N: usize = 5;

/// Per-module SPIR-V size, call, expansion and `Float64` facts of one parity run, keyed by canonical module key.
#[derive(Debug, Default)]
pub struct SpirvAudit {
    rows: std::sync::Mutex<BTreeMap<String, AuditRow>>,
}

fn nearest_rank(sorted: &[f64], pct: usize) -> f64 {
    sorted.get((sorted.len() * pct).div_ceil(100).saturating_sub(1)).copied().unwrap_or(0.0)
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

impl SpirvAudit {
    pub fn observe(&self, key: ModuleKey, scan: &SpirvScan, guest: GuestScan) {
        let row = AuditRow {
            spirv_insns: scan.spirv_insns,
            op_function_calls: scan.op_function_calls,
            float64: scan.float64_types_and_caps(),
            unexpected_float64: scan.unexpected_float64(guest.uses_f64),
            rdna2_insns: guest.rdna2_insns,
            expansion: scan.expansion(guest).filter(|_| guest.in_expansion_scope()),
            over_ceiling: scan.exceeds_expansion_ceiling(guest).is_some(),
        };
        self.rows.lock().unwrap_or_else(|e| e.into_inner()).insert(key.canonical_key(), row);
    }

    pub fn metrics(&self) -> BTreeMap<String, serde_json::Value> {
        use serde_json::json;
        let rows = self.rows.lock().unwrap_or_else(|e| e.into_inner());
        let mut sizes: Vec<u64> = rows.values().map(|r| r.spirv_insns).collect();
        sizes.sort_unstable();
        let mut ratios: Vec<f64> = rows.values().filter_map(|r| r.expansion).collect();
        ratios.sort_by(f64::total_cmp);
        let max_insns = rows.iter().max_by_key(|(k, r)| (r.spirv_insns, std::cmp::Reverse(k.as_str())));
        let max_calls = rows.iter().max_by_key(|(k, r)| (r.op_function_calls, std::cmp::Reverse(k.as_str())));
        let mut ranked: Vec<(&String, &AuditRow, f64)> = rows.iter().filter_map(|(k, r)| r.expansion.map(|x| (k, r, x))).collect();
        ranked.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(b.0)));
        let max_ratio = ranked.first().map(|&(k, _, x)| (k, x));
        let top5: Vec<serde_json::Value> = ranked
            .iter()
            .take(EXPANSION_TOP_N)
            .map(|&(k, r, x)| json!({ "key": k, "ratio": round2(x), "spirv_insns": r.spirv_insns, "rdna2_insns": r.rdna2_insns }))
            .collect();
        let mut m = BTreeMap::new();
        m.insert("spirv_modules".to_string(), json!(rows.len()));
        m.insert("float64_modules".to_string(), json!(rows.values().filter(|r| r.float64).count()));
        m.insert("unexpected_float64_modules".to_string(), json!(rows.values().filter(|r| r.unexpected_float64).count()));
        m.insert("max_spirv_insns".to_string(), json!(max_insns.map_or(0, |(_, r)| r.spirv_insns)));
        m.insert("max_spirv_insns_key".to_string(), json!(max_insns.map(|(k, _)| k.clone())));
        m.insert("median_spirv_insns".to_string(), json!(sizes.get(sizes.len() / 2).copied().unwrap_or(0)));
        m.insert("op_function_calls".to_string(), json!(rows.values().map(|r| r.op_function_calls).sum::<u64>()));
        m.insert("max_op_function_calls".to_string(), json!(max_calls.map_or(0, |(_, r)| r.op_function_calls)));
        m.insert("max_op_function_calls_key".to_string(), json!(max_calls.map(|(k, _)| k.clone())));
        m.insert("expansion_modules".to_string(), json!(ratios.len()));
        m.insert("expansion_p50".to_string(), json!(round2(nearest_rank(&ratios, 50))));
        m.insert("expansion_p90".to_string(), json!(round2(nearest_rank(&ratios, 90))));
        m.insert("expansion_p99".to_string(), json!(round2(nearest_rank(&ratios, 99))));
        m.insert("expansion_max".to_string(), json!(round2(max_ratio.map_or(0.0, |(_, x)| x))));
        m.insert("expansion_max_key".to_string(), json!(max_ratio.map(|(k, _)| k.clone())));
        m.insert("expansion_top5".to_string(), json!(top5));
        m.insert("expansion_excluded_stub_or_bvh".to_string(), json!(rows.len() - ratios.len()));
        m.insert("expansion_ceiling".to_string(), json!(EXPANSION_CEILING));
        m.insert("expansion_ceiling_exceeded".to_string(), json!(rows.values().filter(|r| r.over_ceiling).count()));
        m
    }
}

/// `corpus-gate: expansion top5: ...` payload, or `None` when no module is in the expansion scope.
pub fn render_expansion_top5_line(metrics: &BTreeMap<String, serde_json::Value>) -> Option<String> {
    let top = metrics.get("expansion_top5")?.as_array().filter(|a| !a.is_empty())?;
    let entries: Vec<String> = top
        .iter()
        .map(|e| format!("{} {}x ({}/{})", e["key"].as_str().unwrap_or("-"), e["ratio"], e["spirv_insns"], e["rdna2_insns"]))
        .collect();
    Some(format!("expansion top5 (spirv/rdna2 insns): {}", entries.join("; ")))
}

pub fn render_spirv_audit_line(metrics: &BTreeMap<String, serde_json::Value>) -> String {
    let get = |name: &str| metrics.get(name).map_or_else(|| "-".to_string(), |v| v.to_string().trim_matches('"').to_string());
    format!(
        "spirv: modules={} insns max={} ({}) median={} op_function_calls={} max={} ({}) expansion(rdna2>={}, no bvh) modules={} excluded_stub_or_bvh={} p50={}x p90={}x p99={}x max={}x ({}) ceiling<={}x ceiling_exceeded={} float64_modules={} unexpected_float64_modules={}",
        get("spirv_modules"),
        get("max_spirv_insns"),
        get("max_spirv_insns_key"),
        get("median_spirv_insns"),
        get("op_function_calls"),
        get("max_op_function_calls"),
        get("max_op_function_calls_key"),
        EXPANSION_MIN_RDNA2_INSNS,
        get("expansion_modules"),
        get("expansion_excluded_stub_or_bvh"),
        get("expansion_p50"),
        get("expansion_p90"),
        get("expansion_p99"),
        get("expansion_max"),
        get("expansion_max_key"),
        format!("{EXPANSION_CEILING:.0}"),
        get("expansion_ceiling_exceeded"),
        get("float64_modules"),
        get("unexpected_float64_modules"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use vesuvite_shader::ShaderError;

    fn module(body: &[&[u32]]) -> Vec<u32> {
        let mut words = vec![0x0723_0203, 0x0001_0600, 0, 64, 0];
        for inst in body {
            words.extend_from_slice(inst);
        }
        words
    }

    const CAP_SHADER: [u32; 2] = [2 << 16 | 17, 1];
    const CAP_FLOAT64: [u32; 2] = [2 << 16 | 17, 10];
    const TYPE_F32: [u32; 3] = [3 << 16 | 22, 1, 32];
    const TYPE_F64: [u32; 3] = [3 << 16 | 22, 2, 64];

    #[test]
    fn spirv_scan_counts_instructions_and_detects_float64() {
        let f32_only = SpirvScan::of(&module(&[&CAP_SHADER, &TYPE_F32]));
        assert_eq!(f32_only, SpirvScan { spirv_insns: 2, ..SpirvScan::default() });
        assert!(!f32_only.float64_types_and_caps());
        let cap = SpirvScan::of(&module(&[&CAP_SHADER, &CAP_FLOAT64]));
        assert!(cap.has_float64_cap && !cap.has_float64_type && cap.float64_types_and_caps());
        let ty = SpirvScan::of(&module(&[&CAP_SHADER, &TYPE_F32, &TYPE_F64]));
        assert!(!ty.has_float64_cap && ty.has_float64_type && ty.float64_types_and_caps());
        assert_eq!(ty.spirv_insns, 3);
    }

    const CALL: [u32; 4] = [4 << 16 | 57, 1, 5, 9];

    #[test]
    fn spirv_scan_counts_op_function_calls() {
        let scan = SpirvScan::of(&module(&[&CAP_SHADER, &CALL, &TYPE_F32, &CALL]));
        assert_eq!((scan.spirv_insns, scan.op_function_calls), (4, 2));
        assert_eq!(SpirvScan::of(&module(&[&CAP_SHADER])).op_function_calls, 0);
    }

    #[test]
    fn spirv_scan_stops_at_a_truncated_instruction() {
        let mut words = module(&[&CAP_SHADER]);
        words.extend_from_slice(&[5 << 16 | 22, 2]);
        assert_eq!(SpirvScan::of(&words).spirv_insns, 1);
        assert_eq!(SpirvScan::of(&[]).spirv_insns, 0);
    }

    fn code(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    const S_ENDPGM: u32 = 0xbf81_0000;
    const V_ADD_F32: [u32; 1] = [0x0600_0000 | 1 << 9 | 0x100];
    const V_ADD_F64: [u32; 2] = [0xd564_0000, 0x0002_0500];
    const V_CVT_F64_F32: [u32; 1] = [0x7e00_0000 | 0x10 << 9 | 0x100];

    #[test]
    fn guest_f64_detection_follows_the_decoded_mnemonics() {
        let f32_only = [V_ADD_F32.as_slice(), &[S_ENDPGM]].concat();
        assert_eq!(GuestScan::of(&code(&f32_only)), GuestScan { rdna2_insns: 2, uses_f64: false, uses_bvh: false });
        let add64 = [V_ADD_F64.as_slice(), &[S_ENDPGM]].concat();
        let decoded = vesuvite_shader::gfx10::decode(&code(&add64)).expect("decode v_add_f64");
        assert_eq!(decoded[0].name(), Some("v_add_f64"));
        assert_eq!(GuestScan::of(&code(&add64)), GuestScan { rdna2_insns: 2, uses_f64: true, uses_bvh: false });
        let cvt = [V_CVT_F64_F32.as_slice(), &[S_ENDPGM]].concat();
        let decoded = vesuvite_shader::gfx10::decode(&code(&cvt)).expect("decode v_cvt_f64_f32");
        assert_eq!(decoded[0].name(), Some("v_cvt_f64_f32"));
        assert!(GuestScan::of(&code(&cvt)).uses_f64);
        assert_eq!(GuestScan::of(&[1, 2, 3]), GuestScan::default(), "undecodable code is not evidence of f64");
        assert_eq!(GuestScan::of_container(&[0; 8]), GuestScan::default());
    }

    #[test]
    fn float64_gate_fails_closed_without_guest_f64_and_allows_it_with() {
        let f64_spv = SpirvScan::of(&module(&[&CAP_SHADER, &CAP_FLOAT64]));
        let f32_spv = SpirvScan::of(&module(&[&CAP_SHADER, &TYPE_F32]));
        assert!(f64_spv.unexpected_float64(false));
        assert!(!f64_spv.unexpected_float64(true));
        assert!(!f32_spv.unexpected_float64(false));
        let key = ModuleKey { id: ShaderId { title_be: 0xa1, digest_le: 0xb2 }, wave: 32 };
        let issue = unexpected_float64_issue("g2_module_features", key, Some(HwStage::Cs));
        assert_eq!((issue.gate, issue.severity, issue.code.as_str()), (GateId::G2Features, Severity::Error, UNEXPECTED_FLOAT64_CODE));
        let call_spv = SpirvScan::of(&module(&[&CAP_SHADER, &CALL, &CALL, &TYPE_F32]));
        let big = EXPANSION_MIN_RDNA2_INSNS;
        let guest = |rdna2_insns, uses_f64| GuestScan { rdna2_insns, uses_f64, uses_bvh: false };
        let other = |title_be| ModuleKey { id: ShaderId { title_be, digest_le: 0 }, wave: 32 };
        let audit = SpirvAudit::default();
        audit.observe(key, &f64_spv, guest(big, false));
        audit.observe(ModuleKey { wave: 64, ..key }, &f64_spv, guest(big, true));
        audit.observe(other(0xa2), &f32_spv, guest(big * 4, false));
        audit.observe(other(0xa3), &call_spv, guest(big, false));
        let m = audit.metrics();
        assert_eq!(m["spirv_modules"], 4);
        assert_eq!(m["float64_modules"], 2);
        assert_eq!(m["unexpected_float64_modules"], 1);
        assert_eq!((m["max_spirv_insns"].clone(), m["median_spirv_insns"].clone()), (serde_json::json!(4), serde_json::json!(2)));
        assert_eq!((m["op_function_calls"].clone(), m["max_op_function_calls"].clone()), (serde_json::json!(2), serde_json::json!(2)));
        assert_eq!(m["max_op_function_calls_key"], other(0xa3).canonical_key());
        assert_eq!(m["expansion_modules"], 4);
        assert_eq!(m["expansion_excluded_stub_or_bvh"], 0);
        let ratio = |insns: u64, guest: u64| ((insns as f64 / guest as f64) * 100.0).round() / 100.0;
        assert_eq!(m["expansion_max"], serde_json::json!(ratio(4, big)));
        assert_eq!(m["expansion_max_key"], other(0xa3).canonical_key());
        let line = render_spirv_audit_line(&m);
        assert!(line.contains("unexpected_float64_modules=1") && line.contains("op_function_calls=2") && line.contains("excluded_stub_or_bvh=0"), "{line}");
    }

    const MIMG_BVH_INTERSECT_RAY: [u32; 2] = [0xf000_0000 | (0xe6 & 0x7f) << 18 | 0xe6 >> 7, 0];

    #[test]
    fn guest_bvh_detection_follows_the_decoded_image_bvh_mnemonics() {
        let bvh = [MIMG_BVH_INTERSECT_RAY.as_slice(), &[S_ENDPGM]].concat();
        let decoded = vesuvite_shader::gfx10::decode(&code(&bvh)).expect("decode image_bvh_intersect_ray");
        assert_eq!(decoded[0].name(), Some("image_bvh_intersect_ray"));
        let scan = GuestScan::of(&code(&bvh));
        assert!(scan.uses_bvh && !scan.uses_f64);
        assert!(!GuestScan::of(&code(&[V_ADD_F32.as_slice(), &[S_ENDPGM]].concat())).uses_bvh);
        assert!(!GuestScan { rdna2_insns: EXPANSION_MIN_RDNA2_INSNS, uses_f64: false, uses_bvh: true }.in_expansion_scope());
    }

    fn spv_of(spirv_insns: usize) -> SpirvScan {
        SpirvScan { spirv_insns: spirv_insns as u64, ..SpirvScan::default() }
    }

    #[test]
    fn expansion_excludes_stub_and_bvh_shaders_but_counts_them() {
        let key = |title_be| ModuleKey { id: ShaderId { title_be, digest_le: 0 }, wave: 32 };
        let guest = |rdna2_insns, uses_bvh| GuestScan { rdna2_insns, uses_f64: false, uses_bvh };
        let audit = SpirvAudit::default();
        audit.observe(key(1), &spv_of(1000), guest(EXPANSION_MIN_RDNA2_INSNS - 1, false));
        audit.observe(key(2), &spv_of(90_000), guest(EXPANSION_MIN_RDNA2_INSNS, true));
        audit.observe(key(3), &spv_of(600), guest(EXPANSION_MIN_RDNA2_INSNS, false));
        audit.observe(key(4), &spv_of(5), GuestScan::default());
        let m = audit.metrics();
        assert_eq!((m["spirv_modules"].clone(), m["expansion_modules"].clone(), m["expansion_excluded_stub_or_bvh"].clone()), (serde_json::json!(4), serde_json::json!(1), serde_json::json!(3)));
        assert_eq!((m["expansion_p50"].clone(), m["expansion_p99"].clone(), m["expansion_max"].clone()), (serde_json::json!(3.0), serde_json::json!(3.0), serde_json::json!(3.0)));
        assert_eq!(m["expansion_max_key"], key(3).canonical_key());
        assert_eq!(m["expansion_top5"], serde_json::json!([{ "key": key(3).canonical_key(), "ratio": 3.0, "spirv_insns": 600, "rdna2_insns": 200 }]));
        assert_eq!(m["max_spirv_insns"], 90_000, "size stats still cover every module");
    }

    #[test]
    fn expansion_percentiles_and_top5_rank_descending_with_key_tie_break() {
        let key = |title_be| ModuleKey { id: ShaderId { title_be, digest_le: 0 }, wave: 32 };
        let guest = GuestScan { rdna2_insns: EXPANSION_MIN_RDNA2_INSNS, uses_f64: false, uses_bvh: false };
        let audit = SpirvAudit::default();
        let ratios_x = [1u64, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        for (i, x) in ratios_x.iter().enumerate() {
            audit.observe(key(i as u64 + 1), &spv_of((x * EXPANSION_MIN_RDNA2_INSNS) as usize), guest);
        }
        audit.observe(key(11), &spv_of((10 * EXPANSION_MIN_RDNA2_INSNS) as usize), guest);
        let m = audit.metrics();
        assert_eq!(m["expansion_modules"], 11);
        assert_eq!((m["expansion_p50"].clone(), m["expansion_p90"].clone(), m["expansion_p99"].clone(), m["expansion_max"].clone()), (serde_json::json!(6.0), serde_json::json!(10.0), serde_json::json!(10.0), serde_json::json!(10.0)));
        let mut tied = [key(10).canonical_key(), key(11).canonical_key()];
        tied.sort();
        assert_eq!(m["expansion_max_key"], tied[0]);
        let top = m["expansion_top5"].as_array().expect("top5 array");
        assert_eq!(top.len(), 5);
        let got: Vec<(String, f64)> = top.iter().map(|e| (e["key"].as_str().unwrap().to_string(), e["ratio"].as_f64().unwrap())).collect();
        let want = [(tied[0].clone(), 10.0), (tied[1].clone(), 10.0), (key(9).canonical_key(), 9.0), (key(8).canonical_key(), 8.0), (key(7).canonical_key(), 7.0)];
        assert_eq!(got, want);
        assert_eq!((top[0]["spirv_insns"].clone(), top[0]["rdna2_insns"].clone()), (serde_json::json!(2000), serde_json::json!(200)));
        let line = render_expansion_top5_line(&m).expect("top5 line");
        assert!(line.starts_with("expansion top5") && line.contains(&format!("{} 10.0x (2000/200)", tied[0])), "{line}");
        assert_eq!(render_expansion_top5_line(&SpirvAudit::default().metrics()), None);
    }

    #[test]
    fn expansion_is_absent_without_a_decoded_guest_program() {
        let scan = SpirvScan::of(&module(&[&CAP_SHADER]));
        assert_eq!(scan.expansion(GuestScan::default()), None);
        assert_eq!(scan.expansion(GuestScan { rdna2_insns: 2, uses_f64: false, uses_bvh: false }), Some(0.5));
        let audit = SpirvAudit::default();
        audit.observe(ModuleKey { id: ShaderId { title_be: 1, digest_le: 1 }, wave: 32 }, &scan, GuestScan::default());
        let m = audit.metrics();
        assert_eq!((m["expansion_modules"].clone(), m["expansion_max"].clone()), (serde_json::json!(0), serde_json::json!(0.0)));
    }

    fn spv_ratio(ratio_x10: u64, rdna2_insns: u64) -> SpirvScan {
        SpirvScan { spirv_insns: rdna2_insns * ratio_x10 / 10, ..SpirvScan::default() }
    }

    #[test]
    fn expansion_ceiling_is_fail_closed_only_for_in_scope_modules_above_it() {
        let big = EXPANSION_MIN_RDNA2_INSNS;
        let guest = |rdna2_insns, uses_bvh| GuestScan { rdna2_insns, uses_f64: false, uses_bvh };
        assert_eq!(EXPANSION_CEILING, 40.0);
        assert_eq!(spv_ratio(399, big).exceeds_expansion_ceiling(guest(big, false)), None);
        assert_eq!(spv_ratio(400, big).exceeds_expansion_ceiling(guest(big, false)), None, "the ceiling itself is allowed");
        assert_eq!(spv_ratio(401, big).exceeds_expansion_ceiling(guest(big, false)), Some(40.1));
        assert_eq!(spv_ratio(1000, big - 1).exceeds_expansion_ceiling(guest(big - 1, false)), None, "stubs are out of scope");
        assert_eq!(spv_ratio(1000, big).exceeds_expansion_ceiling(guest(big, true)), None, "BVH shaders are out of scope");
        assert_eq!(spv_ratio(1000, big).exceeds_expansion_ceiling(GuestScan::default()), None, "no decoded guest program");
    }

    #[test]
    fn expansion_ceiling_issue_is_a_g2_error_naming_the_ratio_counts_and_ceiling() {
        let key = ModuleKey { id: ShaderId { title_be: 0xa1, digest_le: 0xb2 }, wave: 32 };
        let issue = expansion_ceiling_issue("g2_module_features", key, Some(HwStage::Cs), 40.1, 8020, 200);
        assert_eq!((issue.gate, issue.severity, issue.code.as_str()), (GateId::G2Features, Severity::Error, EXPANSION_CEILING_CODE));
        assert_eq!(issue.sub_gate.as_deref(), Some("g2_module_features"));
        assert_eq!((issue.key.as_deref(), issue.stage), (Some(key.canonical_key().as_str()), Some(HwStage::Cs)));
        for needle in ["40.10x", "8020", "200", "40x"] {
            assert!(issue.message.contains(needle), "{needle} missing from {}", issue.message);
        }
    }

    #[test]
    fn spirv_audit_reports_the_ceiling_and_counts_only_in_scope_exceedances() {
        let big = EXPANSION_MIN_RDNA2_INSNS;
        let guest = |rdna2_insns, uses_bvh| GuestScan { rdna2_insns, uses_f64: false, uses_bvh };
        let key = |n: u64| ModuleKey { id: ShaderId { title_be: n, digest_le: 0 }, wave: 32 };
        let audit = SpirvAudit::default();
        audit.observe(key(1), &spv_ratio(399, big), guest(big, false));
        audit.observe(key(2), &spv_ratio(401, big), guest(big, false));
        audit.observe(key(3), &spv_ratio(1000, big - 1), guest(big - 1, false));
        audit.observe(key(4), &spv_ratio(1000, big), guest(big, true));
        let m = audit.metrics();
        assert_eq!(m["expansion_ceiling"], serde_json::json!(EXPANSION_CEILING));
        assert_eq!(m["expansion_ceiling_exceeded"], 1);
        let line = render_spirv_audit_line(&m);
        assert!(line.contains("ceiling<=40x") && line.contains("ceiling_exceeded=1"), "{line}");
    }

    #[test]
    fn forbidden_env_vars_cover_every_vesuvite_shader_switch_and_spirv_val_cli() {
        for &sw in vesuvite_shader::SWITCHES {
            assert!(
                FORBIDDEN_PARITY_ENV_VARS.contains(&sw),
                "missing vesuvite_shader::SWITCHES entry {sw}"
            );
        }
        assert!(FORBIDDEN_PARITY_ENV_VARS.contains(&"VSV_SPIRV_VAL_CLI"));
        assert!(check_parity_env_with(|_| None).is_ok());
        assert!(check_parity_env_with(|_| Some(String::new())).is_ok());
        let err = check_parity_env_with(|k| (k == "VSV_SHADER_LOOP_LIMIT").then(|| "0".to_string())).unwrap_err();
        assert_eq!(err, vec![("VSV_SHADER_LOOP_LIMIT".to_string(), "0".to_string())]);
    }

    #[test]
    fn dual_shader_identity_uses_le_digest_and_be_blake3() {
        let mut container = b"DXBC".to_vec();
        container.extend_from_slice(&0x0102_0304_0506_0708u64.to_le_bytes());
        container.extend_from_slice(&[0xaa; 20]);
        let id = ShaderId::from_container_bytes(&container).expect("id");
        assert_eq!(id.digest_le, 0x0102_0304_0506_0708);
        let expected_be = u64::from_be_bytes(blake3::hash(&container).as_bytes()[..8].try_into().unwrap());
        assert_eq!(id.title_be, expected_be);
        assert_ne!(id.title_be, id.digest_le);
        assert!(ShaderId::from_container_bytes(b"short").is_err());
    }

    #[test]
    fn strict_hex64_rejects_uppercase_and_wrong_length() {
        assert_eq!(parse_hex64_strict("aab8d77176217dd0").expect("hex"), 0xaab8d77176217dd0);
        assert!(parse_hex64_strict("AAB8D77176217DD0").is_err());
        assert!(parse_hex64_strict("aab8d771").is_err());
        assert!(parse_hex64_strict("0xaab8d77176217dd0").is_err());
        assert!(parse_hex64_strict("zzb8d77176217dd0").is_err());
    }

    #[test]
    fn counts6_balance_invariant() {
        let ok = Counts6 { expected: 10, executed: 8, compared: 5, refused: 2, faulted: 1, skipped: 2 };
        assert!(ok.balanced());
        let bad_exec = Counts6 { compared: 6, ..ok };
        assert!(!bad_exec.balanced());
        let bad_skip = Counts6 { skipped: 3, ..ok };
        assert!(!bad_skip.balanced());
    }

    #[test]
    fn cell_key_ordering_is_total_and_deterministic() {
        let a = CellKey {
            encoding: Encoding::Sop2,
            opcode: 1,
            wave: 32,
            word_len: 1,
            literal_pos: None,
            nsa_dwords: 0,
            modifiers: String::new(),
        };
        let b = CellKey { encoding: Encoding::Mimg, ..a.clone() };
        let c = CellKey { literal_pos: Some(1), ..a.clone() };
        assert!(a < c);
        assert!(c < b);
        assert_eq!(parse_encoding(encoding_name(Encoding::Mimg)), Some(Encoding::Mimg));
    }

    #[test]
    fn check_fallbacks_reports_ps_quads_and_substitution_failures() {
        let dummy = SpirvShader {
            stage: HwStage::Ps,
            spirv: Vec::new(),
            entry_point: "main",
            workgroup_size: None,
            required_subgroup_size: None,
            mesh_info: None,
            capabilities: vesuvite_shader::emit_spirv::SpirvCapabilities::default(),
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_bindings: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0, 0],
            constant_reads: Vec::new(),
            input_semantics: Vec::new(),
            output_semantics: Vec::new(),
            prim_output_semantics: Vec::new(),
            push_plan: None,
        };
        let form = SpirvForm {
            base: FormBase::Plain,
            local: LocalWaves::Off,
            lane_pairs: false,
            wave_wide: false,
            console_branches: false,
            stall_guard_off: false,
        };
        let clean = TranslatedSpirv {
            shader: dummy.clone(),
            form,
            ps_quads: PsQuads::Live,
            substitution: Substitution::None,
        };
        assert!(check_fallbacks(&clean).is_empty());

        let degraded = TranslatedSpirv {
            shader: dummy,
            form,
            ps_quads: PsQuads::FellBack(ShaderError::Unsupported { offset: 4, what: "quad" }),
            substitution: Substitution::Failed(ShaderError::Unsupported { offset: 8, what: "rt" }),
        };
        assert_eq!(check_fallbacks(&degraded).len(), 2);
    }

    fn w64_feature_profile() -> FeatureProfile {
        FeatureProfile {
            id: "linux-w64-v1".into(),
            kind: "static_offline_profile".into(),
            host_wave: 64,
            target_spirv_env: "vulkan1.3".into(),
            geometry_shader: true,
            tessellation_point_size: false,
            geometry_point_size: false,
            shader_int64: true,
            shader_int16: true,
            shader_int8: true,
            shader_float16: true,
            shader_float64: true,
            shader_image_gather_extended: true,
            shader_storage_image_multisample: true,
            shader_uniform_buffer_array_dynamic_indexing: false,
            shader_sampled_image_array_dynamic_indexing: true,
            shader_storage_buffer_array_dynamic_indexing: true,
            shader_storage_image_array_dynamic_indexing: true,
            shader_clip_distance: true,
            shader_cull_distance: true,
            image_cube_array: true,
            sample_rate_shading: true,
            shader_resource_min_lod: true,
            shader_storage_image_extended_formats: true,
            interpolation_function: true,
            storage_buffer_16bit: true,
            uniform_and_storage_buffer_16bit: true,
            storage_buffer_8bit: true,
            uniform_and_storage_buffer_8bit: true,
            multi_viewport: true,
            shader_output_layer: true,
            shader_output_viewport_index: true,
            shader_draw_parameters: true,
            shader_signed_zero_inf_nan_preserve_float32: true,
            shader_rounding_mode_rte_float32: true,
            shader_buffer_int64_atomics: true,
            shader_shared_int64_atomics: true,
            shader_image_int64_atomics: true,
            storage_image_read_without_format: true,
            storage_image_write_without_format: true,
            subgroup_stages: vec![HwStage::Vs, HwStage::Ps, HwStage::Ms, HwStage::Cs],
            subgroup_ops: SubgroupOps {
                basic: true,
                vote: true,
                arithmetic: true,
                ballot: true,
                shuffle: true,
                shuffle_relative: true,
                quad: true,
                clustered: true,
            },
            subgroup_size_control: true,
            compute_full_subgroups: true,
            min_subgroup_size: 32,
            max_subgroup_size: 64,
            max_compute_workgroup_subgroups: 32,
            required_subgroup_size_stages: vec![HwStage::Ps, HwStage::Ms, HwStage::Cs],
            descriptor_indexing: true,
            runtime_descriptor_array: true,
            shader_uniform_texel_buffer_array_dynamic_indexing: true,
            shader_storage_texel_buffer_array_dynamic_indexing: true,
            shader_uniform_buffer_array_non_uniform_indexing: false,
            shader_sampled_image_array_non_uniform_indexing: true,
            shader_storage_buffer_array_non_uniform_indexing: true,
            shader_storage_image_array_non_uniform_indexing: true,
            shader_uniform_texel_buffer_array_non_uniform_indexing: true,
            shader_storage_texel_buffer_array_non_uniform_indexing: true,
            vulkan_memory_model: true,
            vulkan_memory_model_device_scope: true,
            buffer_device_address: true,
            maintenance4: true,
            ray_query: true,
            mesh_shader: true,
            fragment_shader_barycentric: true,
            fragment_shader_pixel_interlock: true,
            fragment_shader_sample_interlock: false,
            shader_demote_to_helper_invocation: true,
            shader_stencil_export: false,
            shader_maximal_reconvergence: true,
            shader_quad_control: true,
            shader_subgroup_uniform_control_flow: false,
            compute_derivative_group_quads: true,
            compute_derivative_group_linear: true,
        }
    }

    #[test]
    fn feature_profile_round_trips_and_derives_spirv_options() {
        let profile = w64_feature_profile();
        let json = serde_json::to_string(&profile).expect("serialize");
        let back: FeatureProfile = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, profile);
        let opts = back.spirv_options();
        assert!(opts.heap_image_dims);
        assert!(opts.maximal_reconvergence);
        assert!(opts.quad_control);
        assert!(!opts.subgroup_uniform_cf);
        assert!(back.validate().is_ok());

        let invalid_qc = FeatureProfile {
            shader_maximal_reconvergence: false,
            shader_quad_control: true,
            ..back.clone()
        };
        assert!(invalid_qc.validate().is_err());
        assert!(!invalid_qc.spirv_options().quad_control);
        assert_eq!(opts.pinnable_subgroup_stages, Some(SubgroupPinStages::RADV_DEFAULT));
        assert_eq!((opts.pin32_stages, opts.pin64_stages), (Some(SubgroupPinStages::RADV_DEFAULT), Some(SubgroupPinStages::RADV_DEFAULT)));
        let gcn = FeatureProfile { min_subgroup_size: 64, ..back.clone() };
        assert_eq!((gcn.pin_stages(32), gcn.pin_stages(64)), (SubgroupPinStages::NONE, SubgroupPinStages::RADV_DEFAULT));
        let fixed = FeatureProfile { subgroup_size_control: false, ..back.clone() };
        assert_eq!(fixed.pin_stages(32), SubgroupPinStages::NONE);
        assert!(opts.compute.full_subgroups);
        assert!(opts.compute.mesh_full_subgroups);
        assert_eq!(opts.compute.max_compute_wg_x, 2048);
        assert_eq!(opts.compute.max_compute_invocations, 2048);
        assert_eq!(opts.compute.shared_bytes, 48 * 1024);
        assert_eq!(opts.compute.mesh_shared_bytes, 28 * 1024);
        assert_eq!((opts.compute.max_mesh_wg_x, opts.compute.max_mesh_invocations), (128, 128));
    }

    const ALL_CLI_PROFILES: [CliProfile; 5] =
        [CliProfile::P00, CliProfile::P07, CliProfile::P0f, CliProfile::P37, CliProfile::P3f];

    #[test]
    fn cli_profile_parse_label_and_bits() {
        let expected = [("00", 0x00, true), ("07", 0x07, false), ("0f", 0x0f, false), ("37", 0x37, false), ("3f", 0x3f, false)];
        for (profile, (label, bits, bare)) in ALL_CLI_PROFILES.into_iter().zip(expected) {
            assert_eq!(CliProfile::parse("--profile", label), Ok(profile));
            assert_eq!(profile.label(), label);
            assert_eq!(profile.expected_bits(), bits);
            assert_eq!(profile.is_bare(), bare);
            assert_eq!(profile.uses_parity_base(), !bare);
        }
        assert_eq!(CliProfile::default(), CliProfile::P07);
        for bad in ["", "7", "0F", "3F", "01", "1f", "ff", "07 "] {
            let err = CliProfile::parse("--profile", bad).expect_err(bad);
            assert!(err.contains("--profile") && err.contains("00, 07, 0f, 37, or 3f"), "{err}");
        }
    }

    #[test]
    fn profile_overrides_map_to_exact_v2_profile_bits() {
        let profile = w64_feature_profile();
        let with_wave = |opts: SpirvOptions| SpirvOptions {
            host_wave: Some(vesuvite_shader::v2::ir::Width::W64),
            ..opts
        };
        let bits = |opts: &SpirvOptions| vesuvite_shader::v2_options(opts).expect("v2 options").target.profile.bits();

        assert_eq!(bits(&with_wave(base_options())), 0x00);
        assert_eq!(bits(&with_wave(profile.spirv_options())), 0x07);
        for aco in [false, true] {
            for cli in ALL_CLI_PROFILES {
                let overrides = ProfileOverrides::from_cli(cli, aco);
                let opts = with_wave(if cli.uses_parity_base() {
                    profile.spirv_options_with_overrides(overrides)
                } else {
                    overrides.apply(base_options())
                });
                assert_eq!(bits(&opts), cli.expected_bits(), "{cli:?}");
                let fc32 = matches!(cli, CliProfile::P37 | CliProfile::P3f);
                assert_eq!(opts.float_controls_32_only, fc32, "{cli:?}");
                assert_eq!(opts.host_isa_rdna2_aco, aco, "{cli:?}");
                let v2 = vesuvite_shader::v2_options(&opts).expect("v2 options");
                assert_eq!((v2.target.float_controls_32_only, v2.target.host_isa_rdna2_aco), (fc32, aco), "{cli:?}");
            }
        }

        let base = profile.spirv_options();
        let applied = profile.spirv_options_with_overrides(ProfileOverrides::from_cli(CliProfile::P3f, true));
        assert_eq!(
            SpirvOptions {
                native_half: base.native_half,
                ftz32: base.ftz32,
                preserve32: base.preserve32,
                float_controls_32_only: base.float_controls_32_only,
                host_isa_rdna2_aco: base.host_isa_rdna2_aco,
                ..applied
            },
            base
        );
        let preset = SpirvOptions { native_half: true, ftz32: true, ..base_options() };
        let kept = ProfileOverrides::from_cli(CliProfile::P07, false).apply(preset);
        assert_eq!(kept, preset);
    }

    #[test]
    fn parity_report_round_trips_json_and_gates_are_ordered() {
        assert_eq!(GateId::ALL.len(), 7);
        assert_eq!(GateId::ALL[0].as_str(), "g1_descriptors");
        assert_eq!(GateId::ALL[6].as_str(), "g7_accounting");
        let report = ParityReport {
            schema: PARITY_SCHEMA_VERSION.to_string(),
            mode: "check".to_string(),
            certifying: true,
            partial_filter: None,
            compiler: vesuvite_shader::CompilerProvenance::V2,
            status: GateStatus::Pass,
            corpus_path: "corpus.bin".to_string(),
            corpus_sha256: "0".repeat(64),
            corpus_bytes: 0,
            profile_ids: BTreeMap::from([(32, "linux-w32-v1".into()), (64, "linux-w64-v1".into())]),
            overall: Counts6::default(),
            overall_violations: 0,
            overall_known_refused: 0,
            validator_audit: Vec::new(),
            gates: Vec::new(),
            issues: Vec::new(),
            runtime_obligations: vec!["per-VkFormat runtime compatibility is Layer 2".into()],
        };
        let json = serde_json::to_string(&report).expect("serialize");
        let back: ParityReport = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, report);
    }

    #[test]
    fn legacy_v1_feature_profile_without_derivative_fields_defaults_false() {
        let mut raw: serde_json::Value =
            serde_json::from_str(include_str!("../baselines/parity-v1.json")).expect("parse baseline");
        let profiles = raw["profiles"].as_array_mut().expect("profiles array");
        assert!(!profiles.is_empty());
        for prof in profiles.iter_mut() {
            let obj = prof.as_object_mut().expect("profile object");
            obj.remove("compute_derivative_group_quads");
            obj.remove("compute_derivative_group_linear");
            obj.remove("shader_quad_control");
        }
        let legacy_json = serde_json::to_string(&raw).expect("serialize legacy v1");
        let baseline: ParityBaselineConfig = serde_json::from_str(&legacy_json).expect("load legacy v1 baseline");
        assert!(!baseline.profiles.is_empty());
        for prof in &baseline.profiles {
            assert!(!prof.compute_derivative_group_quads);
            assert!(!prof.compute_derivative_group_linear);
            assert!(!prof.shader_quad_control);
        }
    }

    #[test]
    fn parse_hash_list_validates_format_and_duplicates() {
        assert_eq!(
            parse_hash_list("--only", "002e93a6cc2aa355").expect("single"),
            vec![0x002e_93a6_cc2a_a355]
        );
        assert_eq!(
            parse_hash_list("--only-blake3", "002E93A6CC2AA355, 0e64f14fae060d04").expect("pair"),
            vec![0x002e_93a6_cc2a_a355, 0x0e64_f14f_ae06_0d04]
        );
        for bad in [
            "",
            "   ",
            ",",
            ",002e93a6cc2aa355",
            "002e93a6cc2aa355,",
            "002e93a6cc2aa355,,0e64f14fae060d04",
            "002e93a6",
            "002e93a6cc2aa3550",
            "0x002e93a6cc2aa355",
            "002e93a6cc2aa35g",
            "002e93a6cc2aa355,002e93a6cc2aa355",
            "002e93a6cc2aa355,002E93A6CC2AA355",
        ] {
            assert!(parse_hash_list("--only", bad).is_err(), "expected Err for {bad:?}");
            let err = parse_hash_list("--only-blake3", bad).unwrap_err();
            assert!(err.starts_with("--only-blake3"), "{err}");
        }
    }

    #[test]
    fn partial_selection_is_one_predicate_over_limit_only_and_blake3() {
        let id = 0x002e_93a6_cc2a_a355;
        let full = PartialSelection::default();
        assert!(!full.is_partial());
        assert_eq!(full.validate(false), Ok(()));
        assert_eq!(full.validate(true), Ok(()));
        for sel in [
            PartialSelection { limit: Some(5), ..PartialSelection::default() },
            PartialSelection { only: vec![id], ..PartialSelection::default() },
            PartialSelection { only_blake3: vec![id], ..PartialSelection::default() },
            PartialSelection { limit: Some(2), only: vec![id], ..PartialSelection::default() },
            PartialSelection { limit: Some(2), only_blake3: vec![id], ..PartialSelection::default() },
        ] {
            assert!(sel.is_partial(), "{sel:?}");
            assert_eq!(sel.validate(false), Ok(()), "{sel:?}");
            assert!(sel.validate(true).is_err(), "capture must refuse {sel:?}");
        }
        let zero = PartialSelection { limit: Some(0), ..PartialSelection::default() };
        assert!(zero.validate(false).is_err());
        let both = PartialSelection { only: vec![id], only_blake3: vec![id], ..PartialSelection::default() };
        assert!(both.validate(false).is_err());
    }

    #[test]
    fn compiler_selector_accepts_only_v2_and_round_trips() {
        assert_eq!(parse_compiler("v2"), Ok(CompilerProvenance::V2));
        assert_eq!(parse_compiler(compiler_label(CompilerProvenance::V2)), Ok(CompilerProvenance::V2));
        for bad in ["v1", "both", "", "1", "V2", "v3", " v2"] {
            assert!(parse_compiler(bad).is_err(), "{bad:?}");
        }
        assert!(parse_compiler("v1").unwrap_err().contains("retired"));
        let err = check_parity_env_with(|k| (k == "VSV_LOOP_REPORT").then(|| "1".to_string())).unwrap_err();
        assert_eq!(err, vec![("VSV_LOOP_REPORT".to_string(), "1".to_string())]);
    }

    #[test]
    fn partial_parity_report_marks_non_certifying_metadata() {
        let pf = PartialFilter {
            limit: Some(5),
            only: vec!["002e93a6cc2aa355".to_string()],
            only_blake3: Vec::new(),
            total_corpus_shaders: 19_064,
            selected_shaders: 1,
        };
        let banner = format_partial_banner(&pf);
        assert!(banner.contains("NON-CERTIFYING PARTIAL PARITY RUN"));
        assert!(banner.contains("limit=5"));
        assert!(banner.contains("only=002e93a6cc2aa355"));
        assert!(banner.contains("only_blake3=none"));
        assert!(banner.contains("NOT A FULL-CORPUS STAMP"));
        let report = ParityReport {
            schema: PARITY_SCHEMA_VERSION.to_string(),
            mode: PARITY_MODE_PARTIAL.to_string(),
            certifying: false,
            partial_filter: Some(pf.clone()),
            compiler: CompilerProvenance::V2,
            status: GateStatus::Pass,
            corpus_path: "corpus.bin".to_string(),
            corpus_sha256: "0".repeat(64),
            corpus_bytes: 0,
            profile_ids: BTreeMap::new(),
            overall: Counts6::default(),
            overall_violations: 0,
            overall_known_refused: 0,
            validator_audit: Vec::new(),
            gates: Vec::new(),
            issues: Vec::new(),
            runtime_obligations: Vec::new(),
        };
        let json = serde_json::to_string(&report).expect("serialize");
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("json value");
        assert_eq!(parsed["mode"], PARITY_MODE_PARTIAL);
        assert_eq!(parsed["certifying"], false);
        assert_eq!(parsed["partial_filter"]["selected_shaders"], 1);
        assert_eq!(parsed["compiler"], "v2");
        let mut legacy = parsed.clone();
        legacy.as_object_mut().expect("object").remove("compiler");
        let legacy: ParityReport = serde_json::from_value(legacy).expect("legacy report without compiler");
        assert_eq!(legacy.compiler, CompilerProvenance::V2);
        let back: ParityReport = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, report);
    }
}
