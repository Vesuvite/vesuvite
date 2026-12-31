//! Translated SPIR-V shaders kept on disk via `vesuvite-pipeline`'s content-addressed cache.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use vesuvite_gpu_abi::DeviceCapabilities;
use vesuvite_gpu_abi::push_plan::{RootKind, StagePlan};
use vesuvite_pipeline::{Cache, CacheKey};
use vesuvite_shader::emit::StaticSampler;
use vesuvite_shader::emit_spirv::{
    IoSemantic, SpirvCapabilities, SpirvMeshInfo, SpirvOptions, SpirvShader, SubgroupPinStages,
};
use vesuvite_shader::v2::contracts::{EntryFp32Mode, V2Options, execution_model, scan_entry_modes};
use vesuvite_shader::v2::ir::Width;
use vesuvite_shader::{
    CacheIdentity, CompilerProvenance, ComputeLimits, FloatContract, HostKey, HwStage, POLICY_REVISION, RootType, SelectError, Selected,
    ShaderInterface, V2Profile, Validation,
};

const PROFILE_SLOTS: usize = V2Profile::SLOTS;

#[cfg(test)]
thread_local! {
    /// Calls of [`SpirvProfile::active`] on this thread.
    pub(crate) static PROFILE_ASKS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The six effective profile bits ([`V2Profile`]) and the shader interface; the compiler is never one of them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct SpirvProfile {
    bits: V2Profile,
    /// `None` until a shader is asked for: what is kept for all of them does not depend on it.
    interface: Option<ShaderInterface>,
}

impl SpirvProfile {
    /// `quad` survives only with `maximal` ([`V2Profile::new`]).
    pub(crate) const fn new(maximal: bool, heap: bool, quad: bool, half: bool, ftz: bool, preserve: bool) -> Self {
        Self { bits: V2Profile::new(maximal, heap, quad, half, ftz, preserve), interface: None }
    }

    /// The same bits for shaders of `interface`.
    pub(crate) const fn under(self, interface: ShaderInterface) -> Self {
        Self { interface: Some(interface), ..self }
    }

    pub(crate) fn from_caps_and_heap(caps: DeviceCapabilities, versioned_heap_tables: bool) -> Self {
        let certified = certify(&caps);
        Self::new(
            caps.shader_maximal_reconvergence,
            versioned_heap_tables,
            caps.shader_quad_control,
            certified.half,
            certified.ftz32,
            certified.preserve32,
        )
    }

    /// The device's, latched once it exists: neither its capabilities nor where its heap tables lie change after.
    pub(crate) fn active() -> Self {
        #[cfg(test)]
        PROFILE_ASKS.set(PROFILE_ASKS.get() + 1);
        static PROFILE: OnceLock<SpirvProfile> = OnceLock::new();
        match crate::backend::backend() {
            Some(b) => *PROFILE.get_or_init(|| Self::from_caps_and_heap(b.capabilities(), b.keeps_heap_tables())),
            None => Self::default(),
        }
    }

    pub(crate) const fn key_byte(self) -> u8 {
        self.bits.bits()
    }

    pub(crate) const fn interface(self) -> Option<ShaderInterface> {
        self.interface
    }

    const fn slot(self) -> usize {
        self.bits.slot()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) const fn v2(self) -> V2Profile {
        self.bits
    }

    /// The profile bits, certified float bits, pins, float contract and D3 SSBO robustness v2 translates under.
    pub(crate) fn to_options(self, host: &HostIdentity) -> SpirvOptions {
        let p = self.bits;
        let pins = &host.pins;
        SpirvOptions {
            maximal_reconvergence: p.maximal_reconvergence(),
            heap_image_dims: p.heap_image_dims(),
            quad_control: p.quad_control(),
            compiler: CompilerProvenance::V2,
            host_wave: Some(pins.default_width),
            pinnable_subgroup_stages: Some(pins.default_width_mask()),
            pin32_stages: Some(SubgroupPinStages(pins.pin32)),
            pin64_stages: Some(SubgroupPinStages(pins.pin64)),
            subgroup_uniform_cf: pins.uniform_cf,
            compute_derivative_group_quads: pins.derivative_quads,
            compute_derivative_group_linear: pins.derivative_linear,
            native_half: p.native_half(),
            ftz32: p.ftz32(),
            preserve32: p.preserve32(),
            float_contract: host.float,
            driver_floats: host.driver_floats,
            robust_ssbo_loads: host.robust_ssbo_loads,
            zero_init_workgroup_memory: host.zero_init_workgroup_memory,
            host_isa_rdna2_aco: host.host_isa_rdna2_aco,
            float_controls_32_only: host.float_controls_32_only,
            compute: pins.compute,
            interface: self.interface,
            check_picks: crate::pipeline::interface::checks_picks(self.interface),
            ..SpirvOptions::default()
        }
    }
}

/// The options production translates under on a device publishing `caps`, for harnesses that must reproduce them.
#[doc(hidden)]
pub fn host_spirv_options(caps: &DeviceCapabilities, versioned_heap_tables: bool) -> SpirvOptions {
    SpirvProfile::from_caps_and_heap(*caps, versioned_heap_tables).to_options(&HostIdentity::of(caps))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Certified {
    pub(crate) half: bool,
    pub(crate) ftz32: bool,
    pub(crate) preserve32: bool,
}

impl Certified {
    const fn union(self, other: Self) -> Self {
        Self {
            half: self.half || other.half,
            ftz32: self.ftz32 || other.ftz32,
            preserve32: self.preserve32 || other.preserve32,
        }
    }
}

/// A driver range whose float controls were measured to break exactly `bits` of v2's half/ftz/preserve modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DenyRow {
    pub(crate) vendor_id: u32,
    pub(crate) driver_id: u32,
    pub(crate) min_version: u32,
    pub(crate) max_version_excl: u32,
    pub(crate) bits: Certified,
}

#[cfg(test)]
const VENDOR_NVIDIA: u32 = 0x10de;
const DRIVER_ID_NVIDIA_PROPRIETARY: u32 = 4;

/// Allow by caps: a row ships only with a measured float-control defect for its tuple.
const DENYLIST: &[DenyRow] = &[];

pub(crate) const FORCE_SW_F16_ENV: &str = "VSV_FORCE_SW_F16";

/// `VSV_FORCE_SW_F16`, read once; keyed through the profile's half bit, so outside `vesuvite_shader::SWITCHES`.
fn force_sw_f16_env() -> bool {
    static FORCE: OnceLock<bool> = OnceLock::new();
    *FORCE.get_or_init(|| std::env::var(FORCE_SW_F16_ENV).is_ok_and(|v| v == "1"))
}

fn certify(caps: &DeviceCapabilities) -> Certified {
    certify_with(caps, DENYLIST, force_sw_f16_env())
}

/// Every float-control bit the device exposes, minus its denied rows' bits; `force_sw_f16` drops native half.
pub(crate) fn certify_with(caps: &DeviceCapabilities, deny: &[DenyRow], force_sw_f16: bool) -> Certified {
    let denied = deny
        .iter()
        .filter(|r| {
            r.vendor_id == caps.vendor_id
                && r.driver_id == caps.driver_id
                && (r.min_version..r.max_version_excl).contains(&caps.driver_version)
        })
        .fold(Certified::default(), |acc, r| acc.union(r.bits));
    Certified {
        half: caps.shader_float16 && caps.float16_controls && !denied.half && !force_sw_f16,
        ftz32: caps.ftz32 && !denied.ftz32,
        preserve32: caps.preserve32 && !denied.preserve32,
    }
}

/// The subgroup widths and stages v2 may pin on this device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct TargetPins {
    pub(crate) default_width: Width,
    pub(crate) pin32: u32,
    pub(crate) pin64: u32,
    pub(crate) uniform_cf: bool,
    pub(crate) derivative_quads: bool,
    pub(crate) derivative_linear: bool,
    /// Full subgroups and shared memory a split guest wave relies on.
    pub(crate) compute: ComputeLimits,
}

impl TargetPins {
    const fn derivative_bits(self) -> u8 {
        self.derivative_quads as u8 | (self.derivative_linear as u8) << 1
    }

    pub(crate) const fn default_width_mask(self) -> SubgroupPinStages {
        SubgroupPinStages(match self.default_width {
            Width::W32 => self.pin32,
            Width::W64 => self.pin64,
        })
    }
}

/// The vendor policy of `host/linux.rs` `pinnable_stages_from_caps`, intersected with what the device can pin per width.
pub(crate) fn target_pins(caps: &DeviceCapabilities) -> TargetPins {
    let vendor = if caps.is_amd {
        SubgroupPinStages::RADV_DEFAULT.0
    } else if caps.is_nvidia {
        SubgroupPinStages::ALL.0
    } else {
        0
    };
    TargetPins {
        default_width: if caps.max_wave_size.max(32) == 32 { Width::W32 } else { Width::W64 },
        pin32: vendor & caps.pin32_stages,
        pin64: vendor & caps.pin64_stages,
        uniform_cf: caps.subgroup_uniform_cf,
        derivative_quads: caps.compute_derivative_group_quads,
        derivative_linear: caps.compute_derivative_group_linear,
        compute: ComputeLimits::stage_limits(
            caps.compute_full_subgroups,
            caps.max_compute_shared_memory_size,
            caps.max_compute_work_group_size[0],
            caps.max_compute_work_group_invocations,
            caps.mesh_full_subgroups,
            caps.max_mesh_shared_memory_size,
            caps.max_mesh_work_group_size[0],
            caps.max_mesh_work_group_invocations,
        ),
    }
}

/// Device features a v2 module's declared capabilities need enabled (`VUID-VkShaderModuleCreateInfo-pCode-08740`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct ShaderFeatures {
    pub(crate) float64: bool,
    pub(crate) barycentric: bool,
}

impl ShaderFeatures {
    pub(crate) const fn of(caps: &DeviceCapabilities) -> Self {
        Self { float64: caps.shader_float64, barycentric: caps.fragment_shader_barycentric }
    }

    /// Refuses a module declaring a capability whose device feature (or profile bit, for `Float16`) is not enabled.
    pub(crate) fn admit(self, declared: &std::collections::BTreeSet<u32>, native_half: bool) -> Result<(), &'static str> {
        if declared.contains(&9) && !native_half {
            return Err("Float16 without the profile's native half");
        }
        if declared.contains(&10) && !self.float64 {
            return Err("Float64 without the device's shaderFloat64");
        }
        if declared.contains(&5284) && !self.barycentric {
            return Err("FragmentBarycentricKHR without the device's fragmentShaderBarycentric");
        }
        Ok(())
    }
}

pub(crate) const STRICT_FLOAT_ENV: &str = "VSV_STRICT_FLOAT";

/// `NvObservation` iff the NV proprietary driver runs waves of 32 and `VSV_STRICT_FLOAT` is not `1`; every other host is `Exact`.
pub(crate) fn float_contract(nv_proprietary: bool, host_width32: bool, strict_env: Option<&str>) -> FloatContract {
    if nv_proprietary && host_width32 && strict_env != Some("1") {
        FloatContract::NvObservation
    } else {
        FloatContract::Exact
    }
}

/// `VSV_STRICT_FLOAT`, read once; outside `vesuvite_shader::SWITCHES` on purpose (the contract is keyed through [`HostIdentity`]).
fn strict_float_env() -> Option<&'static str> {
    static STRICT: OnceLock<Option<String>> = OnceLock::new();
    STRICT.get_or_init(|| std::env::var(STRICT_FLOAT_ENV).ok()).as_deref()
}

/// What of the host a translation and its cache entries are bound to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct HostIdentity {
    pub(crate) device_uuid: [u8; 16],
    pub(crate) pipeline_cache_uuid: [u8; 16],
    pub(crate) vendor_id: u32,
    pub(crate) driver_id: u32,
    pub(crate) driver_version: u32,
    pub(crate) int8: bool,
    pub(crate) pins: TargetPins,
    pub(crate) features: ShaderFeatures,
    pub(crate) float: FloatContract,
    pub(crate) driver_floats: vesuvite_gpu_abi::DriverFloats,
    pub(crate) robust_ssbo_loads: bool,
    pub(crate) zero_init_workgroup_memory: bool,
    pub(crate) host_isa_rdna2_aco: bool,
    pub(crate) float_controls_32_only: bool,
}

impl HostIdentity {
    pub(crate) fn of(caps: &DeviceCapabilities) -> Self {
        let pins = target_pins(caps);
        Self {
            device_uuid: caps.device_uuid,
            pipeline_cache_uuid: caps.pipeline_cache_uuid,
            vendor_id: caps.vendor_id,
            driver_id: caps.driver_id,
            driver_version: caps.driver_version,
            int8: caps.shader_int8,
            pins,
            features: ShaderFeatures::of(caps),
            float: float_contract(
                caps.is_nvidia && caps.driver_id == DRIVER_ID_NVIDIA_PROPRIETARY,
                pins.default_width == Width::W32,
                strict_float_env(),
            ),
            driver_floats: caps.driver_floats,
            robust_ssbo_loads: caps.pipeline_robustness_ssbo2,
            zero_init_workgroup_memory: caps.zero_init_workgroup_memory,
            host_isa_rdna2_aco: caps.host_isa_rdna2_aco,
            float_controls_32_only: caps.float_controls_32_only,
        }
    }

    /// Latched once a device exists; without one, the identity of no device.
    pub(crate) fn active() -> Self {
        static HOST: OnceLock<HostIdentity> = OnceLock::new();
        match crate::backend::backend() {
            Some(b) => *HOST.get_or_init(|| Self::of(&b.capabilities())),
            None => Self::of(&DeviceCapabilities::default()),
        }
    }

    pub(crate) const fn key(&self) -> HostKey {
        HostKey {
            device_uuid: self.device_uuid,
            pipeline_cache_uuid: self.pipeline_cache_uuid,
            vendor_id: self.vendor_id,
            driver_id: self.driver_id,
            driver_version: self.driver_version,
        }
    }

    fn hash_driver_into(&self, h: &mut blake3::Hasher) {
        h.update(&self.device_uuid);
        h.update(&self.pipeline_cache_uuid);
        h.update(&self.driver_version.to_le_bytes());
        h.update(&self.driver_id.to_le_bytes());
        h.update(&self.vendor_id.to_le_bytes());
    }

    fn hash_into(&self, h: &mut blake3::Hasher) {
        h.update(&[u8::from(self.int8), self.pins.default_width.lanes() as u8]);
        h.update(&self.pins.pin32.to_le_bytes());
        h.update(&self.pins.pin64.to_le_bytes());
        h.update(&[u8::from(self.pins.uniform_cf), self.pins.derivative_bits()]);
        h.update(&[u8::from(self.pins.compute.full_subgroups)]);
        h.update(&self.pins.compute.shared_bytes.to_le_bytes());
        h.update(&self.pins.compute.max_compute_wg_x.to_le_bytes());
        h.update(&self.pins.compute.max_compute_invocations.to_le_bytes());
        h.update(&[u8::from(self.pins.compute.mesh_full_subgroups)]);
        h.update(&self.pins.compute.mesh_shared_bytes.to_le_bytes());
        h.update(&self.pins.compute.max_mesh_wg_x.to_le_bytes());
        h.update(&self.pins.compute.max_mesh_invocations.to_le_bytes());
        h.update(&[
            u8::from(self.zero_init_workgroup_memory),
            u8::from(self.host_isa_rdna2_aco),
            u8::from(self.float_controls_32_only),
        ]);
        h.update(&POLICY_REVISION.to_le_bytes());
    }
}

/// Whether this session runs v2, or why it runs no compiler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ActiveConfig {
    Ok,
    Refused(&'static str),
}

pub(crate) fn config_for(caps: Option<&DeviceCapabilities>) -> ActiveConfig {
    match caps {
        Some(c) if c.null_descriptor => ActiveConfig::Ok,
        Some(_) => ActiveConfig::Refused("v2 needs the device's nullDescriptor"),
        None => ActiveConfig::Refused("v2 needs a device"),
    }
}

/// v2 against the device, latched once the device exists.
pub(crate) fn active_config() -> ActiveConfig {
    #[cfg(test)]
    if let Some(config) = test_device::injected() {
        return config;
    }
    static CONFIG: OnceLock<ActiveConfig> = OnceLock::new();
    if let Some(config) = CONFIG.get() {
        return *config;
    }
    let Some(backend) = crate::backend::backend() else {
        return config_for(None);
    };
    *CONFIG.get_or_init(|| {
        let config = config_for(Some(&backend.capabilities()));
        match config {
            ActiveConfig::Ok => tracing::info!("shader compiler: v2 selected"),
            ActiveConfig::Refused(reason) => tracing::error!(
                reason,
                "shader compiler: selection refused, nothing is translated and no cached pipeline is reused"
            ),
        }
        config
    })
}

pub(crate) type Translator = fn(&[u8], &SpirvOptions) -> Result<Selected, SelectError>;

/// How a session invokes v2: the production single-decode entry, or a custom test translator.
#[derive(Clone, Copy)]
pub(crate) enum TranslateEntry {
    V2,
    #[cfg_attr(not(test), allow(dead_code))]
    Custom(Translator),
}

/// The session's compiler state and the entry that runs it ([`TranslateEntry::V2`] outside tests).
#[derive(Clone, Copy)]
pub(crate) struct Selector {
    pub(crate) config: ActiveConfig,
    pub(crate) entry: TranslateEntry,
}

impl Selector {
    pub(crate) fn active() -> Self {
        Self { config: active_config(), entry: TranslateEntry::V2 }
    }

    /// Ok when v2 runs this session; the refusal otherwise.
    pub(crate) fn ready(self) -> Result<(), String> {
        match self.config {
            ActiveConfig::Ok => Ok(()),
            ActiveConfig::Refused(reason) => Err(format!("shader compiler refused: {reason}")),
        }
    }
}

mod depth_modes;
mod refusals;
pub(crate) use refusals::Kept;
use refusals::NotMade;

static V2_REFUSALS: AtomicU64 = AtomicU64::new(0);

/// v2 translations refused or found disagreeing with their identity since the start.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn v2_refusals() -> u64 {
    V2_REFUSALS.load(Ordering::Relaxed)
}

/// What a v2 record must have been made for to be served.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ExpectV2 {
    pub(crate) options: V2Options,
    pub(crate) host: HostKey,
    pub(crate) build_digest: [u8; 32],
    pub(crate) input_digest: [u8; 32],
    pub(crate) features: ShaderFeatures,
    /// Whether a v2 module served from here, fresh or cached, must pass spirv-val.
    pub(crate) validation: Validation,
}

impl ExpectV2 {
    fn identity(&self, translation: vesuvite_shader::TranslationIdentity) -> CacheIdentity {
        CacheIdentity {
            translation,
            device_uuid: self.host.device_uuid,
            pipeline_cache_uuid: self.host.pipeline_cache_uuid,
            vendor_id: self.host.vendor_id,
            driver_id: self.host.driver_id,
            driver_version: self.host.driver_version,
            policy_revision: POLICY_REVISION,
            build_digest: self.build_digest,
            input_digest: self.input_digest,
        }
    }

    fn admits(&self, id: &CacheIdentity) -> bool {
        id.translation.compiler == CompilerProvenance::V2
            && id.translation.entry_point == ENTRY
            && id.translation.options == self.options
            && *id == self.identity(id.translation.clone())
    }
}

/// The entry point Vulkan pipeline creation asks for (`vesuvite-gpu-vk` `pipeline/compile.rs`).
const ENTRY: &str = "main";

pub(crate) struct ProfileCacheStore {
    root: OnceLock<PathBuf>,
    profiles: [OnceLock<Option<Cache>>; PROFILE_SLOTS],
    /// The host its entries are made for; the active one when unset.
    host: Option<HostIdentity>,
    /// The policy v2 modules are served under; `Validation::production()` when unset.
    validation: Option<Validation>,
    hits: AtomicU64,
    misses: AtomicU64,
    /// Shaders the compiler refused under the records interface, by their entry's key.
    refusals: Mutex<Option<HashMap<CacheKey, &'static str>>>,
}

impl ProfileCacheStore {
    pub(crate) const fn new() -> Self {
        Self::for_host(None)
    }

    const fn for_host(host: Option<HostIdentity>) -> Self {
        Self {
            root: OnceLock::new(),
            profiles: [const { OnceLock::new() }; PROFILE_SLOTS],
            host,
            validation: None,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            refusals: Mutex::new(None),
        }
    }

    #[cfg(test)]
    pub(crate) const fn with_host(host: HostIdentity) -> Self {
        Self::for_host(Some(host))
    }

    #[cfg(test)]
    pub(crate) fn with_validation(mut self, validation: Validation) -> Self {
        self.validation = Some(validation);
        self
    }

    pub(crate) fn host(&self) -> HostIdentity {
        self.host.unwrap_or_else(HostIdentity::active)
    }

    fn validation(&self) -> Validation {
        self.validation.unwrap_or_else(Validation::production)
    }

    pub(crate) fn profile_dir(root: &Path, profile: SpirvProfile) -> PathBuf {
        root.join(format!("c{}", CompilerProvenance::V2.tag())).join(format!("p{:02x}", profile.key_byte()))
    }

    pub(crate) fn set_root(&self, dir: PathBuf) -> Result<(), vesuvite_core::PolicyError> {
        vesuvite_core::ensure_outside_repo(&dir)?;
        let _ = self.root.set(dir);
        Ok(())
    }

    fn bound_cache(&self, profile: SpirvProfile, host: &HostIdentity) -> Option<&Cache> {
        let root = self.root.get()?;
        self.profiles[profile.slot()]
            .get_or_init(|| {
                let sub = Self::profile_dir(root, profile);
                match Cache::open_deferred(sub) {
                    Ok(cache) => {
                        cache.bind_generation(&build_hash_hex_for(profile, host)[..32]);
                        Some(cache)
                    }
                    Err(e) => {
                        tracing::warn!(
                            error = %e,
                            profile = profile.key_byte(),
                            "shader cache: cannot be opened, every shader is translated afresh"
                        );
                        None
                    }
                }
            })
            .as_ref()
    }

    pub(crate) fn mark_generation_complete(&self) {
        for slot in &self.profiles {
            if let Some(Some(cache)) = slot.get() {
                cache.mark_generation_complete();
            }
        }
    }

    pub(crate) fn counts(&self) -> (u64, u64) {
        (self.hits.load(Ordering::Relaxed), self.misses.load(Ordering::Relaxed))
    }

    fn options(&self, quad_masked: bool, dual_src: bool, profile: SpirvProfile) -> (HostIdentity, SpirvOptions) {
        let host = self.host();
        let opts = SpirvOptions { quad_mask: quad_masked, dual_src_blend: dual_src, ..profile.to_options(&host) };
        (host, opts)
    }

    /// What a v2 record of `container` must carry to be served by this store.
    pub(crate) fn expect_v2(
        &self,
        container: &[u8],
        quad_masked: bool,
        dual_src: bool,
        profile: SpirvProfile,
    ) -> Result<ExpectV2, String> {
        let (host, opts) = self.options(quad_masked, dual_src, profile);
        expect_v2(container, &opts, &host, self.validation())
    }

    #[cfg(test)]
    pub(crate) fn spirv_shader_split(
        &self,
        container: &[u8],
        quad_masked: bool,
        dual_src: bool,
        profile: SpirvProfile,
        compute_native: impl Fn(&[u8]) -> Result<NativeMeta, String> + Send + Sync,
        translate: Translator,
    ) -> Result<CachedSpirv, String> {
        self.spirv_shader_split_with(container, quad_masked, dual_src, profile, |c, opts, expect| {
            let (shader, identity) = admit_selected(translate(c, opts), expect)?;
            let native = compute_native(c)?;
            Ok((shader, identity, native))
        })
    }

    /// Translates on cache miss via `entry`, decoding DXBC+RDNA2 once on the production v2 path when `reused` is `None`.
    pub(crate) fn spirv_shader_split_entry(
        &self,
        container: &[u8],
        quad_masked: bool,
        dual_src: bool,
        profile: SpirvProfile,
        reused: Option<&NativeMeta>,
        compute_native: impl Fn(&[u8]) -> Result<NativeMeta, String> + Send + Sync,
        native_from_programs: impl Fn(&[vesuvite_shader::NativeProgram]) -> NativeMeta + Send + Sync,
        entry: TranslateEntry,
    ) -> Result<CachedSpirv, String> {
        self.spirv_shader_split_with(container, quad_masked, dual_src, profile, |c, opts, expect| match entry {
            TranslateEntry::V2 if reused.is_none() => {
                translate_v2_single_decode(c, opts, expect, decode_v2_programs, &native_from_programs)
            }
            TranslateEntry::V2 => {
                let (shader, identity) = admit_selected(vesuvite_shader::translate_selected(c, opts), expect)?;
                Ok((shader, identity, reused.expect("checked above").clone()))
            }
            TranslateEntry::Custom(translate) => {
                let (shader, identity) = admit_selected(translate(c, opts), expect)?;
                let native = match reused {
                    Some(native) => native.clone(),
                    None => compute_native(c)?,
                };
                Ok((shader, identity, native))
            }
        })
    }

    #[cfg(test)]
    pub(crate) fn spirv_shader_split_single_decode_with(
        &self,
        container: &[u8],
        quad_masked: bool,
        dual_src: bool,
        profile: SpirvProfile,
        decode: impl Fn(&[u8]) -> Result<Vec<vesuvite_shader::NativeProgram>, vesuvite_shader::ShaderError> + Send + Sync,
        native_from_programs: impl Fn(&[vesuvite_shader::NativeProgram]) -> NativeMeta + Send + Sync,
    ) -> Result<CachedSpirv, String> {
        self.spirv_shader_split_with(container, quad_masked, dual_src, profile, |c, opts, expect| {
            translate_v2_single_decode(c, opts, expect, &decode, &native_from_programs)
        })
    }

    fn spirv_shader_split_with(
        &self,
        container: &[u8],
        quad_masked: bool,
        dual_src: bool,
        profile: SpirvProfile,
        make: impl Fn(&[u8], &SpirvOptions, &ExpectV2) -> Result<Made, NotMade> + Send + Sync,
    ) -> Result<CachedSpirv, String> {
        let request = refusals::Request { container, quad_masked, dual_src, profile };
        if let Some(reason) = self.refusal(&request) {
            return Err(refusals::kept_text(reason));
        }
        let make = |c: &[u8], opts: &SpirvOptions, expect: &ExpectV2| {
            make(c, opts, expect).map_err(|miss| {
                self.keep_refusal(&request, &miss);
                miss.why
            })
        };
        let (host, opts) = self.options(quad_masked, dual_src, profile);
        let expect = expect_v2(container, &opts, &host, self.validation())?;
        let Some(cache) = self.bound_cache(profile, &host) else {
            return make(container, &opts, &expect).map(in_memory);
        };
        let header = key_header(profile, &host);
        let id = spirv_cache_id(quad_masked, dual_src);
        let ran = AtomicBool::new(false);
        let made: Mutex<Option<Result<Made, String>>> = Mutex::new(None);
        // A failed publish still leaves the admitted translation available in memory.
        let kept = |cache_error: &str| {
            let parts = made.lock().unwrap_or_else(|e| e.into_inner()).take()?.ok()?;
            tracing::warn!(quad_masked, dual_src, error = cache_error, "shader cache (spirv): entry not stored or not read back, the translation is used from memory");
            self.misses.fetch_add(1, Ordering::Relaxed);
            Some(in_memory(parts))
        };
        for _ in 0..2 {
            let converted = cache.get_or_convert_parts(id, ENTRY_VERSION, &[&header, container], || {
                ran.store(true, Ordering::Relaxed);
                let parts = make(container, &opts, &expect);
                let record = parts.as_ref().map_err(|e| anyhow::Error::msg(e.clone())).map(|(shader, identity, native)| {
                    let _zone = vesuvite_tracy::zone!("shader cache: encode spirv");
                    encode_record(shader, native, identity)
                });
                *made.lock().unwrap_or_else(|e| e.into_inner()) = Some(parts);
                record
            });
            let path = match converted {
                Ok(path) => path,
                Err(e) => {
                    let error = format!("{e:#}");
                    if let Some(t) = kept(&error) {
                        return Ok(t);
                    }
                    if !ran.load(Ordering::Relaxed) {
                        tracing::warn!(quad_masked, dual_src, error, "shader cache (spirv): entry unreachable, translated without it");
                        return make(container, &opts, &expect).map(in_memory);
                    }
                    return Err(error);
                }
            };
            if let Some(parts) = made.lock().unwrap_or_else(|e| e.into_inner()).take() {
                self.misses.fetch_add(1, Ordering::Relaxed);
                let mut cached = in_memory(parts?);
                cached.cache_path = Some(path);
                return Ok(cached);
            }
            let read = {
                let _zone = vesuvite_tracy::zone!("shader cache: read spirv");
                std::fs::read(&path).ok().and_then(|b| reopen_v2(&b, &expect))
            };
            if let Some((shader, bytes, native, identity)) = read {
                self.hits.fetch_add(1, Ordering::Relaxed);
                tracing::trace!(path = %path.display(), "shader cache (spirv): from the cache");
                return Ok(CachedSpirv { shader, bytes, native, cache_path: Some(path), translated_now: false, identity });
            }
            tracing::debug!(path = %path.display(), "shader cache (spirv): entry unreadable or not this request's, translated again");
            let _ = std::fs::remove_file(&path);
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        make(container, &opts, &expect).map(in_memory)
    }
}

fn expect_v2(container: &[u8], opts: &SpirvOptions, host: &HostIdentity, validation: Validation) -> Result<ExpectV2, String> {
    Ok(ExpectV2 {
        options: vesuvite_shader::v2_options(opts).map_err(|e| format!("v2 options: {e:?}"))?,
        host: host.key(),
        build_digest: build_digest(),
        input_digest: *blake3::hash(container).as_bytes(),
        features: host.features,
        validation,
    })
}

fn decode_v2_programs(container: &[u8]) -> Result<Vec<vesuvite_shader::NativeProgram>, vesuvite_shader::ShaderError> {
    let c = vesuvite_shader::Container::parse(container)?;
    let dxil = c
        .part(vesuvite_shader::FourCC::DXIL)
        .ok_or(vesuvite_shader::ShaderError::Malformed("no DXIL part"))?;
    vesuvite_shader::native_programs(dxil.data)
}

fn translate_v2_single_decode(
    container: &[u8],
    opts: &SpirvOptions,
    expect: &ExpectV2,
    decode: impl FnOnce(&[u8]) -> Result<Vec<vesuvite_shader::NativeProgram>, vesuvite_shader::ShaderError>,
    native_from_programs: impl FnOnce(&[vesuvite_shader::NativeProgram]) -> NativeMeta,
) -> Result<Made, NotMade> {
    let mut programs = match decode(container) {
        Ok(programs) => programs,
        Err(error) => {
            return Err(admit_selected(
                Err(SelectError { compiler: opts.compiler, error: vesuvite_shader::SelectFailure::Input(error) }),
                expect,
            )
            .unwrap_err());
        }
    };
    let Some(primary_idx) = programs
        .iter()
        .position(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms))
    else {
        return Err(admit_selected(
            Err(SelectError {
                compiler: opts.compiler,
                error: vesuvite_shader::SelectFailure::Input(vesuvite_shader::ShaderError::Unsupported {
                    offset: 0,
                    what: "a container without a vertex, pixel, compute or mesh program",
                }),
            }),
            expect,
        )
        .unwrap_err());
    };
    let Some(host_wave) = opts.host_wave else {
        return Err(admit_selected(
            Err(SelectError {
                compiler: opts.compiler,
                error: vesuvite_shader::SelectFailure::Options("host width unset"),
            }),
            expect,
        )
        .unwrap_err());
    };
    // Compute native metadata before console_abi::apply patches primary.code.
    let native = native_from_programs(&programs);
    let mut primary = programs.swap_remove(primary_idx);
    drop(programs);
    vesuvite_shader::console_abi::apply(&mut primary, host_wave);
    let (shader, identity) = admit_selected(vesuvite_shader::translate_raw_selected(container, &primary, opts), expect)?;
    Ok((shader, identity, native))
}

/// v2's translation, its identity checked against the request and its code against the identity.
fn admit_selected(
    selected: Result<Selected, SelectError>,
    expect: &ExpectV2,
) -> Result<(SpirvShader, CacheIdentity), NotMade> {
    let refused = |e: String| {
        V2_REFUSALS.fetch_add(1, Ordering::Relaxed);
        NotMade::from(e)
    };
    let selected = selected.map_err(|e| NotMade { refused: refusals::reason_of(&e.error), ..refused(e.to_string()) })?;
    if selected.compiler != CompilerProvenance::V2 {
        return Err(refused(format!("V2 compiler asked, {:?} answered", selected.compiler)));
    }
    let shader = selected.translated.shader;
    let Some(translation) = selected.translation_identity else {
        return Err(refused("V2 translation without the matching identity".to_owned()));
    };
    let identity = expect.identity(translation);
    if !expect.admits(&identity) {
        return Err(refused("v2 translation identity disagrees with the request".to_owned()));
    }
    verify_payload(&shader.spirv, &shader, &identity, expect.features)
        .map_err(|e| refused(format!("v2 code disagrees with its identity: {e}")))?;
    expect
        .validation
        .admit(&shader.spirv, identity.translation.options.target.target_env)
        .map_err(|e| refused(format!("v2 code refused by spirv-val: {e}")))?;
    let _ = depth_modes::note(&identity.translation);
    Ok((shader, identity))
}

/// The stored code and its decoded metadata against the identity they were stored with.
fn verify_payload(
    words: &[u32],
    shader: &SpirvShader,
    id: &CacheIdentity,
    features: ShaderFeatures,
) -> Result<(), &'static str> {
    let e = &id.translation.execution;
    let profile = id.translation.options.target.profile;
    if shader.stage != e.stage {
        return Err("decoded stage");
    }
    if shader.push_plan.is_none() {
        return Err("a shader without a push plan");
    }
    if shader.entry_point != ENTRY || id.translation.entry_point != ENTRY {
        return Err("entry point is not main");
    }
    let scan = scan_entry_modes(words)?;
    if scan.name != ENTRY.as_bytes() {
        return Err("entry point is not main");
    }
    if Some(scan.model) != execution_model(e.stage) {
        return Err("execution model");
    }
    if scan.local != e.physical || scan.local != shader.workgroup_size {
        return Err("LocalSize");
    }
    if shader.required_subgroup_size != e.pinned.map(Width::lanes) {
        return Err("required subgroup size");
    }
    if scan.maximal != e.maximal {
        return Err("MaximallyReconvergesKHR");
    }
    if scan.quad_derivatives() != e.quad_derivatives {
        return Err("quad derivatives");
    }
    let fp32_allowed = match scan.fp32 {
        EntryFp32Mode::Unconstrained => true,
        EntryFp32Mode::FlushToZero => profile.ftz32(),
        EntryFp32Mode::Preserve => profile.preserve32(),
    };
    if scan.fp32 != e.fp32_mode || !fp32_allowed {
        return Err("32-bit denorm mode");
    }
    if scan.depth != e.depth.mode() {
        return Err("depth test mode");
    }
    if scan.half_modes && !profile.native_half() {
        return Err("16-bit denorm mode without native half");
    }
    features.admit(&scan.capabilities, profile.native_half())
}

fn words_of(bytes: &[u8]) -> Option<Vec<u32>> {
    (bytes.len() % 4 == 0).then(|| bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

static CACHE: ProfileCacheStore = ProfileCacheStore::new();

pub(crate) fn global_store() -> &'static ProfileCacheStore {
    &CACHE
}

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    if let Err(e) = CACHE.set_root(dir) {
        tracing::warn!(error = %e, "shader cache: cannot be opened, every shader is translated afresh");
    }
}

/// Marks the end of a generation pass in the shader cache, if there is one; never under a refused compiler.
#[allow(dead_code)]
pub(crate) fn mark_generation_complete() {
    mark_generation_complete_under(active_config(), &CACHE);
}

pub(crate) fn mark_generation_complete_under(config: ActiveConfig, store: &ProfileCacheStore) {
    if config == ActiveConfig::Ok {
        store.mark_generation_complete();
    }
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    CACHE.counts()
}

/// The modules of this file; `vesuvite-shader/tests/sources.rs` compares the list with their declarations.
const OWN_MODULES: &[(&str, &str)] = &[
    ("shader_cache/depth_modes.rs", include_str!("shader_cache/depth_modes.rs")),
    ("shader_cache/refusals.rs", include_str!("shader_cache/refusals.rs")),
];

/// What identifies this translator: the BLAKE3 of its sources
/// (`vesuvite_shader::sources`: the rules by hash are not among them, each
/// program's key takes its own, [`cached`]), of this file and its modules (the entries' encoding), of
/// the package version, and of the translation settings it runs with (the loop limit, the clean-up passes, and every
/// `VSV_` switch a translation reads, `vesuvite_shader::SWITCHES`).
fn base_build() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| {
        let limit = vesuvite_shader::emit::loop_limit();
        if limit != vesuvite_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::info!(
                limit,
                "VSV_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        let mut hash = blake3::Hasher::new();
        hash.update(b"vesuvite-shader-cache/base/v5");
        hash.update(vesuvite_shader::source_digest());
        let own = [("shader_cache.rs", include_str!("shader_cache.rs"))];
        hash.update(&vesuvite_shader::digest_of(own.iter().chain(OWN_MODULES).copied().collect::<Vec<_>>().into_iter()));
        hash.update(env!("CARGO_PKG_VERSION").as_bytes());
        hash.update(&limit.to_le_bytes());
        // So are the switches a translation reads: without them here a
        // run with a translator switch set is served the translations an
        // earlier run of the same executable cached with the switch unset.
        for name in vesuvite_shader::SWITCHES {
            hash.update(name.as_bytes());
            hash.update(b"=");
            if let Some(value) = std::env::var_os(name) {
                hash.update(value.as_encoded_bytes());
            }
            hash.update(&[0]);
        }
        *hash.finalize().as_bytes()
    })
}

/// `vesuvite_shader::build_digest` of v2 with the values of the switches it reads; no header, alias, UUID or key.
pub(crate) fn build_digest() -> [u8; 32] {
    static DIGEST: OnceLock<[u8; 32]> = OnceLock::new();
    *DIGEST.get_or_init(|| {
        let values: Vec<Vec<u8>> = vesuvite_shader::SWITCHES
            .iter()
            .map(|name| match std::env::var_os(name) {
                Some(value) => [&[1u8][..], value.as_encoded_bytes()].concat(),
                None => vec![0],
            })
            .collect();
        let parts: Vec<&[u8]> = values.iter().map(Vec::as_slice).collect();
        vesuvite_shader::build_digest(CompilerProvenance::V2, &parts)
    })
}

pub(crate) fn build_for(profile: SpirvProfile, host: &HostIdentity) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(base_build());
    hash.update(b"build_for/v5");
    hash.update(&[CompilerProvenance::V2.tag(), profile.key_byte()]);
    hash.update(&build_digest());
    host.hash_driver_into(&mut hash);
    hash.update(&[
        host.float.tag(),
        host.driver_floats.bits(),
        u8::from(host.robust_ssbo_loads),
        u8::from(host.zero_init_workgroup_memory),
        u8::from(host.host_isa_rdna2_aco),
        u8::from(host.float_controls_32_only),
    ]);
    host.hash_into(&mut hash);
    *hash.finalize().as_bytes()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub(crate) fn build_hash_hex_for(profile: SpirvProfile, host: &HostIdentity) -> &'static str {
    static HEXES: Mutex<Option<HashMap<(SpirvProfile, HostIdentity), &'static str>>> = Mutex::new(None);
    let mut memo = HEXES.lock().unwrap_or_else(|e| e.into_inner());
    memo.get_or_insert_with(HashMap::new)
        .entry((profile, *host))
        .or_insert_with(|| Box::leak(hex(&build_for(profile, host)).into_boxed_str()))
}

/// Differs from every [`build_for`]: no warm alias or warmed name resolves under a refused compiler.
pub(crate) fn refused_hash_hex(reason: &'static str, host: &HostIdentity) -> &'static str {
    static HEXES: Mutex<Option<HashMap<(&'static str, HostIdentity), &'static str>>> = Mutex::new(None);
    let mut memo = HEXES.lock().unwrap_or_else(|e| e.into_inner());
    memo.get_or_insert_with(HashMap::new).entry((reason, *host)).or_insert_with(|| {
        let mut hash = blake3::Hasher::new();
        hash.update(b"vesuvite-shader-cache/refused/v1");
        hash.update(&(reason.len() as u64).to_le_bytes());
        hash.update(reason.as_bytes());
        host.hash_driver_into(&mut hash);
        host.hash_into(&mut hash);
        Box::leak(hex(hash.finalize().as_bytes()).into_boxed_str())
    })
}

pub(crate) fn build_hash_hex_under(config: ActiveConfig, profile: SpirvProfile, host: &HostIdentity) -> &'static str {
    match config {
        ActiveConfig::Ok => build_hash_hex_for(profile, host),
        ActiveConfig::Refused(reason) => refused_hash_hex(reason, host),
    }
}

/// Folded into every pipeline alias (`host/sidecar.rs`) and warmed name (`blobs/vk_cache.rs`).
pub(crate) fn build_hash_hex() -> &'static str {
    build_hash_hex_under(active_config(), SpirvProfile::active(), &HostIdentity::active())
}

const KEYED_V2: usize = 32 + 1 + 1 + 4 + 4 + 1 + 1 + 1 + 1 + 1 + 1 + 4 + 4 + 4 + 1 + 4 + 4 + 4 + 1 + 1 + 1;

/// The key header hashed with the container into an entry's key; never stored. The records interface stands at its end, with the check of picks where it is on; the lists nowhere.
pub(crate) fn key_header(profile: SpirvProfile, host: &HostIdentity) -> Vec<u8> {
    debug_assert!(usize::from(profile.key_byte()) < PROFILE_SLOTS);
    let mut out = Vec::with_capacity(KEYED_V2);
    out.extend_from_slice(&build_for(profile, host));
    out.extend([u8::from(host.pins.default_width == Width::W32), profile.key_byte()]);
    out.extend(host.pins.pin32.to_le_bytes());
    out.extend(host.pins.pin64.to_le_bytes());
    out.extend([
        u8::from(host.pins.uniform_cf),
        host.pins.derivative_bits(),
        host.float.tag(),
        u8::from(host.robust_ssbo_loads),
        u8::from(host.pins.compute.full_subgroups),
    ]);
    out.extend(host.pins.compute.shared_bytes.to_le_bytes());
    out.extend(host.pins.compute.max_compute_wg_x.to_le_bytes());
    out.extend(host.pins.compute.max_compute_invocations.to_le_bytes());
    out.push(u8::from(host.pins.compute.mesh_full_subgroups));
    out.extend(host.pins.compute.mesh_shared_bytes.to_le_bytes());
    out.extend(host.pins.compute.max_mesh_wg_x.to_le_bytes());
    out.extend(host.pins.compute.max_mesh_invocations.to_le_bytes());
    out.push(host.driver_floats.bits());
    out.extend([
        u8::from(host.zero_init_workgroup_memory),
        u8::from(host.host_isa_rdna2_aco),
        u8::from(host.float_controls_32_only),
    ]);
    debug_assert_eq!(out.len(), KEYED_V2);
    out.extend(crate::pipeline::interface::key_bytes(profile.interface));
    out
}

const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

const SPIRV_MAGIC: &[u8; 4] = b"VSP4";

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NativeMeta {
    pub(crate) used: Vec<vesuvite_shader::UsedResource>,
    pub(crate) stores: bool,
    pub(crate) stores_by_address: bool,
    pub(crate) stores_images: bool,
    pub(crate) threads: Option<[u32; 3]>,
    /// The root parameters with words ([`vesuvite_shader::root_params`]).
    pub(crate) roots: Vec<(u8, RootKind)>,
}

pub(crate) struct CachedSpirv {
    pub(crate) shader: SpirvShader,
    pub(crate) bytes: Arc<[u8]>,
    pub(crate) native: NativeMeta,
    pub(crate) cache_path: Option<PathBuf>,
    /// Translated by this call, not read from the cache.
    pub(crate) translated_now: bool,
    /// What the code was checked against.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) identity: CacheIdentity,
}

pub(crate) fn spirv_cache_id(quad_masked: bool, dual_src: bool) -> &'static str {
    match (quad_masked, dual_src) {
        (false, false) => "shader.spv",
        (true, false) => "shader-quad-mask.spv",
        (false, true) => "shader-dual-src.spv",
        (true, true) => "shader-quad-mask-dual-src.spv",
    }
}

const ENTRY_VERSION: u32 = 2;

/// Where the entry of a variant is found; `header` is [`key_header`].
fn entry_key(quad_masked: bool, dual_src: bool, header: &[u8], container: &[u8]) -> CacheKey {
    CacheKey::of_parts(spirv_cache_id(quad_masked, dual_src), ENTRY_VERSION, &[header, container])
}

/// A translation and its console metadata, as made before it is stored.
type Made = (SpirvShader, CacheIdentity, NativeMeta);

/// A translation served from memory, with no cache entry behind it.
fn in_memory((mut shader, identity, native): Made) -> CachedSpirv {
    let bytes = Arc::from(shader.spirv_bytes());
    shader.spirv = Vec::new();
    CachedSpirv { shader, bytes, native, cache_path: None, translated_now: true, identity }
}

/// The code of the `VSV2` entry at `path`, only when it was made for `expect`.
pub(crate) fn read_spirv_bytes_from_path(path: &Path, expect: &ExpectV2) -> Option<Arc<[u8]>> {
    let bytes = std::fs::read(path).ok()?;
    reopen_v2(&bytes, expect).map(|(_, code, _, _)| code)
}

const V2_MAGIC: &[u8; 4] = b"VSV2";

/// `VSV2 ‖ u32 header length ‖ CacheIdentity::header ‖ VSP4 entry`.
fn encode_record(shader: &SpirvShader, native: &NativeMeta, identity: &CacheIdentity) -> Vec<u8> {
    let body = encode_spirv(shader, native);
    let header = identity.header();
    let mut out = Vec::with_capacity(8 + header.len() + body.len());
    out.extend_from_slice(V2_MAGIC);
    out.extend((header.len() as u32).to_le_bytes());
    out.extend(header);
    out.extend(body);
    out
}

/// A v2 entry, served only once its identity is `expect`'s and its stored code agrees with that identity.
pub(crate) fn reopen_v2(
    bytes: &[u8],
    expect: &ExpectV2,
) -> Option<(SpirvShader, Arc<[u8]>, NativeMeta, CacheIdentity)> {
    let (magic, rest) = bytes.split_first_chunk::<4>()?;
    let (len, _) = rest.split_first_chunk::<4>()?;
    if magic != V2_MAGIC {
        return None;
    }
    let end = 8usize.checked_add(u32::from_le_bytes(*len) as usize)?;
    let identity = CacheIdentity::decode(bytes.get(8..end)?)?;
    if !expect.admits(&identity) {
        return None;
    }
    let (shader, code, native) = decode_spirv_split(identity.reopen(&bytes[8..])?)?;
    let words = words_of(&code)?;
    if let Err(e) = verify_payload(&words, &shader, &identity, expect.features) {
        tracing::debug!(error = e, "shader cache (spirv): v2 entry's code disagrees with its identity");
        return None;
    }
    if let Err(e) = expect.validation.admit(&words, identity.translation.options.target.target_env) {
        tracing::debug!(error = e, "shader cache (spirv): v2 entry's code refused by spirv-val");
        return None;
    }
    let _ = depth_modes::note(&identity.translation);
    Some((shader, code, native, identity))
}

fn encode_semantics(out: &mut Vec<u8>, sems: &[IoSemantic]) {
    out.extend((sems.len() as u32).to_le_bytes());
    for s in sems {
        out.extend((s.name.len() as u32).to_le_bytes());
        out.extend(s.name.as_bytes());
        out.extend(s.index.to_le_bytes());
        out.push(s.kind);
        out.push(s.comp);
        out.extend(s.row.to_le_bytes());
        out.push(s.col);
        out.push(s.cols);
        out.extend(s.location.to_le_bytes());
        out.push(s.component);
        out.push(u8::from(s.per_primitive));
        out.extend(s.var_id.to_le_bytes());
    }
}

fn resource_code(kind: vesuvite_shader::ResourceType) -> u32 {
    use vesuvite_shader::ResourceType;
    match kind {
        ResourceType::Srv => 0,
        ResourceType::Sampler => 1,
        ResourceType::Cbv => 2,
        ResourceType::Uav => 3,
        ResourceType::Other(v) => 4 + u32::from(v),
    }
}

fn resource_type(code: u32) -> Option<vesuvite_shader::ResourceType> {
    use vesuvite_shader::ResourceType;
    Some(match code {
        0 => ResourceType::Srv,
        1 => ResourceType::Sampler,
        2 => ResourceType::Cbv,
        3 => ResourceType::Uav,
        x => ResourceType::Other(u8::try_from(x - 4).ok()?),
    })
}

fn encode_native(out: &mut Vec<u8>, n: &NativeMeta) {
    out.extend((n.used.len() as u32).to_le_bytes());
    for u in &n.used {
        for v in [resource_code(u.kind), root_code(u.root), u.table_offset_dwords, u.lower_bound, u.stride] {
            out.extend(v.to_le_bytes());
        }
        out.extend([u.dwords, u.user_data, u.slot]);
    }
    out.extend([u8::from(n.stores), u8::from(n.stores_by_address), u8::from(n.stores_images)]);
    match n.threads {
        Some(threads) => {
            out.push(1);
            for v in threads {
                out.extend(v.to_le_bytes());
            }
        }
        None => out.push(0),
    }
    out.extend((n.roots.len() as u32).to_le_bytes());
    for &(slot, kind) in &n.roots {
        let code = match kind {
            RootKind::Table => 0,
            RootKind::View => 1,
            RootKind::Constants(_) => 2,
        };
        out.extend([slot, code, kind.words()]);
    }
}

fn encode_spirv(s: &SpirvShader, native: &NativeMeta) -> Vec<u8> {
    let mut out = SPIRV_MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.spirv.len() as u32);
    for &w in &s.spirv {
        word(&mut out, w);
    }
    match s.workgroup_size {
        Some([x, y, z]) => {
            out.push(1);
            word(&mut out, x);
            word(&mut out, y);
            word(&mut out, z);
        }
        None => out.push(0),
    }
    match s.required_subgroup_size {
        Some(v) => {
            out.push(1);
            word(&mut out, v);
        }
        None => out.push(0),
    }
    match s.mesh_info {
        Some(m) => {
            out.push(1);
            word(&mut out, m.max_vertices);
            word(&mut out, m.max_primitives);
            out.push(m.topology);
        }
        None => out.push(0),
    }
    out.extend(s.capabilities.0.to_le_bytes());
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter, u, v, w, t.mip_lod_bias.to_bits(), t.max_anisotropy,
            t.comparison, t.border, t.min_lod.to_bits(), t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    word(&mut out, s.half_views.len() as u32);
    for &(slot, dword) in &s.half_views {
        word(&mut out, u32::from(slot));
        word(&mut out, dword);
    }
    word(&mut out, s.half_accesses);
    for n in s.lds_meetings {
        word(&mut out, n);
    }
    word(&mut out, s.constant_reads.len() as u32);
    for &(slot, dword, end, computed) in &s.constant_reads {
        for value in [u32::from(slot), dword, end, computed] {
            word(&mut out, value);
        }
    }
    encode_semantics(&mut out, &s.input_semantics);
    encode_semantics(&mut out, &s.output_semantics);
    encode_semantics(&mut out, &s.prim_output_semantics);
    encode_native(&mut out, native);
    // Last and without a mark: `verify_payload` asks for it.
    if let Some(plan) = &s.push_plan {
        plan.encode(&mut out);
    }
    out
}

fn decode_spirv_split(bytes: &[u8]) -> Option<(SpirvShader, Arc<[u8]>, NativeMeta)> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn byte(&mut self) -> Option<u8> {
            Some(self.take(1)?[0])
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn u64(&mut self) -> Option<u64> {
            Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
        }
        fn semantics(&mut self) -> Option<Vec<IoSemantic>> {
            let n = self.word()? as usize;
            let mut out = Vec::with_capacity(n.min(256));
            for _ in 0..n {
                let name_len = self.word()? as usize;
                let name = std::str::from_utf8(self.take(name_len)?).ok()?.to_owned();
                out.push(IoSemantic {
                    name,
                    index: self.word()?,
                    kind: self.byte()?,
                    comp: self.byte()?,
                    row: self.word()?,
                    col: self.byte()?,
                    cols: self.byte()?,
                    location: self.word()?,
                    component: self.byte()?,
                    per_primitive: self.byte()? != 0,
                    var_id: self.word()?,
                });
            }
            Some(out)
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != SPIRV_MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let n = r.word()? as usize;
    let raw_spv = r.take(n.checked_mul(4)?)?;
    let workgroup_size = match r.byte()? {
        0 => None,
        1 => Some([r.word()?, r.word()?, r.word()?]),
        _ => return None,
    };
    let required_subgroup_size = match r.byte()? {
        0 => None,
        1 => Some(r.word()?),
        _ => return None,
    };
    let mesh_info = match r.byte()? {
        0 => None,
        1 => Some(SpirvMeshInfo { max_vertices: r.word()?, max_primitives: r.word()?, topology: r.byte()? }),
        _ => return None,
    };
    let capabilities = SpirvCapabilities(r.u64()?);
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let n = r.word()? as usize;
    let mut half_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        half_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let half_accesses = r.word()?;
    let lds_meetings = [r.word()?, r.word()?];
    let n = r.word()? as usize;
    let mut constant_reads = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        constant_reads.push((u8::try_from(r.word()?).ok()?, r.word()?, r.word()?, r.word()?));
    }
    let input_semantics = r.semantics()?;
    let output_semantics = r.semantics()?;
    let prim_output_semantics = r.semantics()?;
    let n = r.word()? as usize;
    let mut used = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        used.push(vesuvite_shader::UsedResource {
            kind: resource_type(r.word()?)?,
            root: root_type(r.word()?),
            table_offset_dwords: r.word()?,
            lower_bound: r.word()?,
            stride: r.word()?,
            dwords: r.byte()?,
            user_data: r.byte()?,
            slot: r.byte()?,
        });
    }
    let stores = r.byte()? != 0;
    let stores_by_address = r.byte()? != 0;
    let stores_images = r.byte()? != 0;
    let threads = match r.byte()? {
        0 => None,
        1 => Some([r.word()?, r.word()?, r.word()?]),
        _ => return None,
    };
    let n = r.word()? as usize;
    let mut roots = Vec::with_capacity(n.min(64));
    for _ in 0..n {
        let slot = r.byte()?;
        let kind = match (r.byte()?, r.byte()?) {
            (0, _) => RootKind::Table,
            (1, _) => RootKind::View,
            (2, words) => RootKind::Constants(words),
            _ => return None,
        };
        roots.push((slot, kind));
    }
    let push_plan = match r.0 {
        [] => None,
        plan => Some(StagePlan::decode(plan)?),
    };
    let native = NativeMeta { used, stores, stores_by_address, stores_images, threads, roots };
    let shader = SpirvShader {
        stage,
        spirv: Vec::new(),
        entry_point: "main",
        workgroup_size,
        required_subgroup_size,
        mesh_info,
        capabilities,
        user_data: Vec::new(),
        samplers,
        static_samplers,
        root_bindings: Vec::new(),
        half_views,
        half_accesses,
        lds_meetings,
        constant_reads,
        input_semantics,
        output_semantics,
        prim_output_semantics,
        push_plan,
    };
    Some((shader, Arc::from(raw_spv), native))
}

#[cfg(test)]
pub(crate) mod test_device;

#[cfg(test)]
mod config_tests;

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use vesuvite_shader::emit_spirv::{PsQuads, Substitution, TranslatedSpirv};
    use vesuvite_shader::v2::contracts::{BarrierTrace, Convergence, Execution, Phase, Remap, WaveModel};
    use vesuvite_shader::{SelectFailure, TranslationIdentity};
    use std::cell::Cell;

    thread_local! {
        static CALLS: Cell<u32> = const { Cell::new(0) };
    }

    /// Calls of the test translators on this thread.
    pub(crate) fn calls() -> u32 {
        CALLS.with(Cell::get)
    }

    pub(crate) fn count() {
        CALLS.with(|n| n.set(n.get() + 1));
    }

    pub(crate) fn caps(seed: u8) -> DeviceCapabilities {
        DeviceCapabilities {
            vendor_id: 0x1002,
            driver_id: 3,
            driver_version: 7,
            device_uuid: [seed; 16],
            pipeline_cache_uuid: [seed ^ 0x5a; 16],
            null_descriptor: true,
            ..Default::default()
        }
    }

    pub(crate) fn host(seed: u8) -> HostIdentity {
        HostIdentity::of(&caps(seed))
    }

    fn v2_err(error: SelectFailure) -> SelectError {
        SelectError { compiler: CompilerProvenance::V2, error }
    }

    /// v2's sealed compute fixture, whatever the container.
    pub(crate) fn fixture(_: &[u8], opts: &SpirvOptions) -> Result<Selected, SelectError> {
        count();
        fixture_v2(opts, |_| {})
    }

    /// The plan of a stage that reads nothing, as the compiler makes one for every shader.
    fn reads_nothing() -> vesuvite_gpu_abi::push_plan::StagePlan {
        use vesuvite_gpu_abi::push_plan::{Side, StagePlan, place_roots};
        StagePlan::seal(Side::Compute, place_roots([]).expect("no roots"), Vec::new(), None, 0).expect("nothing breaks a rule")
    }

    pub(crate) fn fixture_v2(opts: &SpirvOptions, edit: impl FnOnce(&mut Selected)) -> Result<Selected, SelectError> {
        let options = vesuvite_shader::v2_options(opts).map_err(v2_err)?;
        let out = vesuvite_shader::v2::fixture_translation(HwStage::Cs, options).map_err(|e| v2_err(e.into()))?;
        let t = vesuvite_shader::project_v2(out);
        let mut selected = Selected {
            compiler: CompilerProvenance::V2,
            translated: TranslatedSpirv {
                shader: t.view().shader.clone(),
                form: t.view().form,
                ps_quads: PsQuads::NotPixel,
                substitution: Substitution::None,
            },
            translation_identity: Some(t.identity().clone()),
            loop_caps: t.loop_caps().to_vec(),
            uniform_left: t.uniform_left().to_vec(),
        };
        selected.translated.shader.push_plan = Some(reads_nothing());
        edit(&mut selected);
        Ok(selected)
    }

    pub(crate) const RELABEL_GENERATOR: u32 = 0x4c41_5232;

    /// v2's module re-tagged (generator word) under an identity read back from its own modes.
    pub(crate) fn relabeled(container: &[u8], opts: &SpirvOptions) -> Result<Selected, SelectError> {
        count();
        relabel(container, opts)
    }

    pub(crate) fn relabel(container: &[u8], opts: &SpirvOptions) -> Result<Selected, SelectError> {
        let mut selected = vesuvite_shader::translate_selected(container, opts)?;
        let shader = &mut selected.translated.shader;
        shader.spirv[2] = RELABEL_GENERATOR;
        let options = vesuvite_shader::v2_options(opts).map_err(v2_err)?;
        let scan = scan_entry_modes(&shader.spirv).map_err(|what| v2_err(SelectFailure::Options(what)))?;
        let width = options.target.default_width;
        let execution = Execution {
            stage: shader.stage,
            guest: width,
            effective: width,
            pinned: shader.required_subgroup_size.and_then(Width::from_lanes),
            model: WaveModel::Native(width),
            logical: scan.local,
            physical: scan.local,
            remap: Remap::Identity,
            barriers: BarrierTrace(Vec::new()),
            convergence: Convergence::Independent,
            maximal: scan.maximal,
            quad_derivatives: scan.quad_derivatives(),
            fp32_mode: scan.fp32,
            depth: selected.translation_identity.as_ref().map_or_else(Default::default, |t| t.execution.depth),
        };
        selected.compiler = CompilerProvenance::V2;
        selected.translation_identity =
            Some(TranslationIdentity { compiler: CompilerProvenance::V2, entry_point: "main", options, execution });
        Ok(selected)
    }

    /// Refuses every request, as v2 does what it cannot yet lower.
    pub(crate) fn refusing(_: &[u8], opts: &SpirvOptions) -> Result<Selected, SelectError> {
        count();
        Err(SelectError {
            compiler: opts.compiler,
            error: SelectFailure::Refused { phase: Phase::Structure, offset: Some(0), obligation: "test refusal" },
        })
    }

    pub(crate) struct TempDir(pub(crate) PathBuf);

    impl TempDir {
        pub(crate) fn new(label: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!("vesuvite-shader-cache-{label}-{}-{id}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create temp shader cache dir");
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// The entry files under `dir`, journals and stamps aside.
    pub(crate) fn entries(dir: &Path) -> Vec<PathBuf> {
        let mut out = Vec::new();
        let Ok(read) = std::fs::read_dir(dir) else {
            return out;
        };
        for entry in read.flatten() {
            let path = entry.path();
            if entry.file_name().to_string_lossy().starts_with('.') {
                continue;
            }
            if path.is_dir() {
                out.extend(entries(&path));
            } else {
                out.push(path);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{self, TempDir, calls, entries, host};
    use super::*;
    use vesuvite_shader::CompilerProvenance::V2;
    use std::collections::HashSet;

    fn native() -> NativeMeta {
        use vesuvite_shader::{ResourceType, UsedResource};
        let used = |kind, root, slot| UsedResource {
            kind,
            root,
            table_offset_dwords: 12,
            lower_bound: 3,
            stride: 8,
            dwords: 8,
            user_data: 4,
            slot,
        };
        NativeMeta {
            used: vec![
                used(ResourceType::Srv, RootType::Table, 0),
                used(ResourceType::Sampler, RootType::ImmediateSampler, 1),
                used(ResourceType::Cbv, RootType::Descriptor, 2),
                used(ResourceType::Uav, RootType::ResourceHeap, 3),
                used(ResourceType::Other(250), RootType::Other(7), 4),
            ],
            stores: true,
            stores_by_address: false,
            stores_images: true,
            threads: Some([8, 4, 2]),
            roots: vec![(0, RootKind::Table), (1, RootKind::View), (3, RootKind::Constants(4))],
        }
    }

    mod push_plan;
    mod refusals;

    fn temp_entry(name: &str, bytes: &[u8]) -> PathBuf {
        let path = std::env::temp_dir().join(format!("vesuvite-vsp2-{}-{name}", std::process::id()));
        std::fs::write(&path, bytes).expect("write test entry");
        path
    }

    fn sample() -> SpirvShader {
        SpirvShader {
            stage: HwStage::Ms,
            spirv: vec![0x0723_0203, 0x0001_0600, 0x1234_5678],
            entry_point: "main",
            workgroup_size: Some([64, 2, 1]),
            required_subgroup_size: Some(32),
            mesh_info: Some(SpirvMeshInfo { max_vertices: 128, max_primitives: 64, topology: 2 }),
            capabilities: SpirvCapabilities(SpirvCapabilities::WAVE_OPS | SpirvCapabilities::MESH_SHADING),
            user_data: Vec::new(),
            samplers: vec![[1, 2, 3, 4]],
            static_samplers: vec![StaticSampler {
                filter: 0x15,
                address: [1, 2, 3],
                mip_lod_bias: -0.5,
                max_anisotropy: 16,
                comparison: 4,
                border: 2,
                min_lod: 0.0,
                max_lod: 13.0,
            }],
            root_bindings: Vec::new(),
            half_views: vec![(1, 16)],
            half_accesses: 7,
            lds_meetings: [3, 1],
            constant_reads: vec![(0, 4, 16, 1)],
            input_semantics: vec![IoSemantic {
                name: "POSITION".to_owned(),
                index: 0,
                kind: 0,
                comp: 9,
                row: 0,
                col: 0,
                cols: 3,
                location: 0,
                component: 0,
                per_primitive: false,
                var_id: 11,
            }],
            output_semantics: vec![IoSemantic {
                name: "TEXCOORD".to_owned(),
                index: 1,
                kind: 0,
                comp: 9,
                row: 1,
                col: 0,
                cols: 2,
                location: 1,
                component: 0,
                per_primitive: false,
                var_id: 22,
            }],
            prim_output_semantics: vec![IoSemantic {
                name: "PRIMID".to_owned(),
                index: 0,
                kind: 1,
                comp: 1,
                row: 2,
                col: 0,
                cols: 1,
                location: 2,
                component: 0,
                per_primitive: true,
                var_id: 33,
            }],
            push_plan: None,
        }
    }

    fn p(bits: u8) -> SpirvProfile {
        SpirvProfile { bits: V2Profile::from_bits(bits).expect("canonical profile bits"), interface: Some(ShaderInterface::Records { k_high: 0 }) }
    }

    fn cs() -> Vec<u8> {
        crate::pipeline::host::sidecar::test_containers::minimal_cs_container()
    }

    fn ps() -> Vec<u8> {
        crate::pipeline::host::sidecar::test_containers::minimal_ps_dual_target_container()
    }

    fn split(
        store: &ProfileCacheStore,
        container: &[u8],
        quad: bool,
        dual_src: bool,
        profile: SpirvProfile,
        translate: Translator,
    ) -> Result<CachedSpirv, String> {
        store.spirv_shader_split(container, quad, dual_src, profile, |_| Ok(native()), translate)
    }

    fn rooted(dir: &TempDir, host: HostIdentity) -> ProfileCacheStore {
        let store = ProfileCacheStore::with_host(host);
        store.set_root(dir.0.clone()).expect("temp dir outside repo");
        store
    }

    fn header_len(record: &[u8]) -> usize {
        8 + u32::from_le_bytes(record[4..8].try_into().unwrap()) as usize
    }

    fn framed(header: &[u8], len: usize, body: &[u8]) -> Vec<u8> {
        let mut out = V2_MAGIC.to_vec();
        out.extend((len as u32).to_le_bytes());
        out.extend(header);
        out.extend(body);
        out
    }

    /// Rewrites a v2 entry's stored module and metadata under its unchanged identity header.
    fn rewrite_v2(path: &Path, edit: impl FnOnce(&mut SpirvShader)) {
        let record = std::fs::read(path).expect("read v2 entry");
        let (head, body) = record.split_at(header_len(&record));
        let (mut shader, code, native) = decode_spirv_split(body).expect("v2 body");
        shader.spirv = words_of(&code).expect("whole words");
        edit(&mut shader);
        let mut out = head.to_vec();
        out.extend(encode_spirv(&shader, &native));
        std::fs::write(path, out).expect("write rewritten v2 entry");
    }

    fn find_op(words: &[u32], opcode: u32, operand: Option<(usize, u32)>) -> usize {
        let mut i = 5;
        while i < words.len() {
            let n = (words[i] >> 16) as usize;
            if words[i] & 0xffff == opcode && operand.is_none_or(|(at, v)| words[i + at] == v) {
                return i;
            }
            i += n;
        }
        panic!("opcode {opcode} not found");
    }

    fn insert_mode(words: &mut Vec<u32>, mode: &[u32]) {
        let at = find_op(words, 16, Some((2, 17)));
        let entry = words[at + 1];
        let inst: Vec<u32> = [(2 + mode.len() as u32) << 16 | 16, entry].into_iter().chain(mode.iter().copied()).collect();
        words.splice(at..at, inst);
    }

    /// An `OpExtension` right behind the module's capabilities, and an `OpCapability` ahead of them: the order SPIR-V asks for.
    fn insert_preamble(words: &mut Vec<u32>, extension: Option<&str>, capability: Option<u32>) {
        let first = find_op(words, 17, None);
        if let Some(name) = extension {
            let mut at = first;
            while words[at] & 0xffff == 17 {
                at += (words[at] >> 16) as usize;
            }
            let mut bytes = name.as_bytes().to_vec();
            bytes.resize((bytes.len() / 4 + 1) * 4, 0);
            let head = ((1 + bytes.len() as u32 / 4) << 16) | 10;
            words.splice(at..at, std::iter::once(head).chain(bytes.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()))));
        }
        if let Some(c) = capability {
            words.splice(first..first, [(2 << 16) | 17, c]);
        }
    }

    #[test]
    fn spirv_encode_decode_round_trip() {
        let mut orig = sample();
        let encoded = encode_spirv(&orig, &native());
        let (decoded, bytes, decoded_native) = decode_spirv_split(&encoded).expect("decode_spirv_split");
        assert!(decoded.spirv.is_empty(), "the code is held once, in the bytes");
        assert_eq!(&bytes[..], orig.spirv_bytes());
        assert_eq!(decoded_native, native());
        orig.spirv = Vec::new();
        assert_eq!(decoded, orig);
        assert!(decode_spirv_split(&encoded[..encoded.len() - 1]).is_none());
        let mut longer = encoded.clone();
        longer.push(0);
        assert!(decode_spirv_split(&longer).is_none());
        let mut native = native();
        native.threads = None;
        native.used.clear();
        let (_, _, decoded_native) = decode_spirv_split(&encode_spirv(&decoded, &native)).expect("no threads, no used");
        assert_eq!(decoded_native, native);
    }

    #[test]
    fn spirv_cache_id_distinguishes_all_ps_variants() {
        assert_eq!(spirv_cache_id(false, false), "shader.spv");
        assert_eq!(spirv_cache_id(true, false), "shader-quad-mask.spv");
        assert_eq!(spirv_cache_id(false, true), "shader-dual-src.spv");
        assert_eq!(spirv_cache_id(true, true), "shader-quad-mask-dual-src.spv");
    }

    fn spv_has_maximal_reconvergence(bytes: &[u8]) -> (bool, bool) {
        use vesuvite_shader::emit_spirv::types::{exec_mode, op};
        assert!(bytes.len() >= 20 && bytes.len() % 4 == 0, "valid SPIR-V byte length");
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(words[0], 0x0723_0203, "SPIR-V magic");
        let mut entry_id = None;
        let mut has_ext = false;
        let mut has_mode = false;
        let mut i = 5;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let opcode = (words[i] & 0xffff) as u16;
            assert!(wc >= 1 && i + wc <= words.len(), "valid SPIR-V instruction");
            let ops = &words[i + 1..i + wc];
            if opcode == op::ENTRY_POINT && ops.len() >= 2 {
                entry_id = Some(ops[1]);
            } else if opcode == op::EXTENSION {
                let raw: Vec<u8> = ops.iter().flat_map(|w| w.to_le_bytes()).collect();
                let nul = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
                if &raw[..nul] == b"SPV_KHR_maximal_reconvergence" {
                    has_ext = true;
                }
            } else if opcode == op::EXECUTION_MODE && ops.len() >= 2 {
                if Some(ops[0]) == entry_id && ops[1] == exec_mode::MAXIMALLY_RECONVERGES_KHR {
                    has_mode = true;
                }
            }
            i += wc;
        }
        (has_ext, has_mode)
    }

    fn set_file_age(path: &Path, age: std::time::Duration) {
        let when = std::time::SystemTime::now() - age;
        std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .expect("open file to backdate")
            .set_modified(when)
            .expect("backdate file mtime");
    }

    #[test]
    fn spirv_profile_caps_key_byte_and_options() {
        let profiles = [
            (false, false, false, false, 0u8, "p00"),
            (true, false, false, false, 1u8, "p01"),
            (false, true, false, false, 2u8, "p02"),
            (true, true, false, false, 3u8, "p03"),
            (true, false, true, true, 5u8, "p05"),
            (true, true, true, true, 7u8, "p07"),
        ];
        let h = host(1);
        let mut hexes = HashSet::new();
        let root = Path::new("/tmp/vesuvite-profile-root");
        for (reconv, dims, cap_quad, expected_quad, key, sub) in profiles {
            let caps = DeviceCapabilities {
                shader_maximal_reconvergence: reconv,
                shader_quad_control: cap_quad,
                ..Default::default()
            };
            let profile = SpirvProfile::from_caps_and_heap(caps, dims);
            assert_eq!(profile.v2().quad_control(), expected_quad);
            assert_eq!(profile.key_byte(), key);
            assert_eq!(ProfileCacheStore::profile_dir(root, profile), root.join("c2").join(sub));
            let opts = profile.to_options(&h);
            assert_eq!(opts.maximal_reconvergence, reconv);
            assert_eq!(opts.heap_image_dims, dims);
            assert_eq!(opts.quad_control, expected_quad);
            let hex = build_hash_hex_for(profile, &h);
            assert_eq!(hex.len(), 64);
            assert!(hexes.insert(hex), "each profile must have a distinct build hash");
        }
        for dims in [false, true] {
            let uncoupled_caps = DeviceCapabilities {
                shader_maximal_reconvergence: false,
                shader_quad_control: true,
                ..Default::default()
            };
            let profile = SpirvProfile::from_caps_and_heap(uncoupled_caps, dims);
            assert!(!profile.v2().quad_control(), "from_caps_and_heap must gate quad_control on maximal_reconvergence");
            assert_eq!(profile.key_byte(), (dims as u8) << 1);
            assert!(!profile.to_options(&h).quad_control);
            let raw = SpirvProfile::new(false, dims, true, false, false, false);
            assert_eq!(raw, profile, "new normalizes quad := maximal && quad");
            assert_eq!(raw.key_byte(), (dims as u8) << 1);
        }
    }

    #[test]
    fn all_64_patterns_normalize_to_48_effective_keys() {
        let h = host(1);
        let root = Path::new("/tmp/vesuvite-k2-root");
        let mut keys = HashSet::new();
        let mut hexes = HashSet::new();
        for bits in 0u8..64 {
            let b = |i: u8| bits & (1 << i) != 0;
            let profile = SpirvProfile::new(b(0), b(1), b(2), b(3), b(4), b(5));
            assert!(profile.key_byte() < 64);
            assert_eq!(profile.v2().quad_control(), b(0) && b(2), "quad survives only with maximal");
            keys.insert(profile.key_byte());
            assert_eq!(
                ProfileCacheStore::profile_dir(root, profile),
                root.join("c2").join(format!("p{:02x}", profile.key_byte()))
            );
            hexes.insert(build_hash_hex_for(profile, &h));
            let o = profile.under(ShaderInterface::Records { k_high: 0 }).to_options(&h);
            assert_eq!((o.compiler, o.host_wave), (V2, Some(h.pins.default_width)));
            assert_eq!((o.maximal_reconvergence, o.heap_image_dims, o.quad_control), (b(0), b(1), b(0) && b(2)));
            assert_eq!((o.native_half, o.ftz32, o.preserve32), (b(3), b(4), b(5)));
            let target = vesuvite_shader::v2_options(&o).expect("v2 options").target;
            assert_eq!(target.profile, profile.v2(), "the bits round-trip into v2");
            assert_eq!(target.default_width, h.pins.default_width);
            assert_eq!((target.pin32_stages, target.pin64_stages), (h.pins.pin32, h.pins.pin64));
            assert_eq!(target.compute, h.pins.compute);
        }
        assert_eq!(keys.len(), 48);
        assert_eq!(hexes.len(), 48, "48 effective keys");
    }

    #[test]
    fn key_byte_33_is_the_profile() {
        let caps = DeviceCapabilities {
            is_amd: true,
            max_wave_size: 64,
            pin32_stages: SubgroupPinStages::ALL.0,
            pin64_stages: SubgroupPinStages::CS | SubgroupPinStages::VS,
            subgroup_uniform_cf: true,
            ..test_support::caps(1)
        };
        let h = HostIdentity::of(&caps);
        assert_eq!(h.pins.default_width, Width::W64);
        assert_eq!(h.pins.pin32, SubgroupPinStages::RADV_DEFAULT.0, "vendor policy intersects the device's mask");
        assert_eq!(h.pins.pin64, SubgroupPinStages::CS);
        assert_eq!(h.pins.default_width_mask().0, SubgroupPinStages::CS);
        for bits in [0x00, 0x05, 0x2a, 0x3f] {
            let profile = p(bits);
            let header = key_header(profile, &h);
            assert_eq!(&header[..32], &build_for(profile, &h));
            let interface = crate::pipeline::interface::key_bytes(profile.interface);
            assert_eq!((header.len(), &header[KEYED_V2..]), (KEYED_V2 + interface.len(), &interface[..]));
            assert_eq!(header[32], 0, "a wave64 host");
            assert_eq!(header[33], profile.key_byte());
            assert!(header[33] < 64);
            assert_eq!(&header[34..38], &h.pins.pin32.to_le_bytes());
            assert_eq!(&header[38..42], &h.pins.pin64.to_le_bytes());
            assert_eq!(header[42..47], [1, 0, 0, 0, 0]);
            assert_eq!(header[47..51], ComputeLimits::CORE_SHARED_BYTES.to_le_bytes(), "an unknown device holds core shared memory");
            assert_eq!(header[51..55], ComputeLimits::CORE_WG_X.to_le_bytes());
            assert_eq!(header[55..59], ComputeLimits::CORE_INVOCATIONS.to_le_bytes());
            assert_eq!(header[59], 0);
            assert_eq!(header[60..64], ComputeLimits::CORE_SHARED_BYTES.to_le_bytes());
            assert_eq!(header[64..68], ComputeLimits::CORE_WG_X.to_le_bytes());
            assert_eq!(header[68..72], ComputeLimits::CORE_INVOCATIONS.to_le_bytes());
            assert_eq!(header[72], 0, "an unknown device proves no float conversion");
        }
    }

    #[test]
    fn driver_floats_never_alias_in_keys_or_warm_names() {
        use vesuvite_gpu_abi::DriverFloats;
        let answers = [(false, false), (true, false), (false, true), (true, true)].map(|(int_casts, half_rounding)| DriverFloats { int_casts, half_rounding });
        for profile in [p(0x00), p(0x3f)] {
            let (mut builds, mut hexes) = (HashSet::new(), HashSet::new());
            for driver_floats in answers {
                let h = HostIdentity::of(&DeviceCapabilities { driver_floats, ..test_support::caps(1) });
                assert_eq!(key_header(profile, &h)[72], driver_floats.bits());
                assert_eq!(profile.to_options(&h).driver_floats, driver_floats);
                assert!(builds.insert(build_for(profile, &h)), "{driver_floats:?}");
                assert!(hexes.insert(build_hash_hex_for(profile, &h)), "{driver_floats:?}");
            }
        }
    }

    fn nv_caps(max_wave_size: u32, driver_id: u32) -> DeviceCapabilities {
        DeviceCapabilities { is_nvidia: true, vendor_id: VENDOR_NVIDIA, driver_id, max_wave_size, ..test_support::caps(1) }
    }

    #[test]
    fn float_contract_selection_matrix() {
        for strict in [None, Some(""), Some("0"), Some("true"), Some("1")] {
            for nv in [false, true] {
                for w32 in [false, true] {
                    let want = if nv && w32 && strict != Some("1") { FloatContract::NvObservation } else { FloatContract::Exact };
                    assert_eq!(float_contract(nv, w32, strict), want, "nv={nv} w32={w32} strict={strict:?}");
                }
            }
        }
        assert_eq!(float_contract(true, true, None), FloatContract::NvObservation);
        assert_eq!(float_contract(true, true, Some("1")), FloatContract::Exact);
        assert_eq!(float_contract(false, true, None), FloatContract::Exact, "RADV and any non-NV host");
        assert_eq!(float_contract(true, false, None), FloatContract::Exact, "wave64");
    }

    #[test]
    fn host_identity_selects_the_float_contract_from_the_device() {
        let nv_w32 = if strict_float_env() == Some("1") { FloatContract::Exact } else { FloatContract::NvObservation };
        assert_eq!(HostIdentity::of(&nv_caps(32, DRIVER_ID_NVIDIA_PROPRIETARY)).float, nv_w32);
        assert_eq!(HostIdentity::of(&nv_caps(64, DRIVER_ID_NVIDIA_PROPRIETARY)).float, FloatContract::Exact, "NV w64");
        assert_eq!(HostIdentity::of(&nv_caps(32, 22)).float, FloatContract::Exact, "NV vendor, not the proprietary driver");
        for max_wave_size in [32, 64] {
            let radv = DeviceCapabilities { is_amd: true, max_wave_size, ..test_support::caps(1) };
            assert_eq!(HostIdentity::of(&radv).float, FloatContract::Exact, "RADV w{max_wave_size}");
        }
        assert_eq!(HostIdentity::of(&DeviceCapabilities::default()).float, FloatContract::Exact, "no device");
    }

    #[test]
    fn v2_options_carry_the_float_contract() {
        let exact = host(1);
        let relaxed = HostIdentity { float: FloatContract::NvObservation, ..exact };
        for (h, want) in [(exact, FloatContract::Exact), (relaxed, FloatContract::NvObservation)] {
            assert_eq!(p(0).to_options(&h).float_contract, want);
            assert_eq!(vesuvite_shader::v2_options(&p(0).to_options(&h)).expect("v2 options").float, want);
        }
    }

    #[test]
    fn exact_and_nv_observation_never_alias_in_keys_or_warm_names() {
        let exact = host(1);
        let relaxed = HostIdentity { float: FloatContract::NvObservation, ..exact };
        for (a, b) in [(exact, relaxed), (relaxed, exact)] {
            for bits in [0x00, 0x3f] {
                let profile = p(bits);
                assert_ne!(build_for(profile, &a), build_for(profile, &b));
                assert_ne!(build_hash_hex_for(profile, &a), build_hash_hex_for(profile, &b), "warm alias and warmed name");
                assert_ne!(key_header(profile, &a), key_header(profile, &b));
                assert_ne!(key_header(profile, &a)[..32], key_header(profile, &b)[..32]);
            }
        }
    }

    /// F509/F511: a split admitted on full subgroups or a device's shared memory never serves a host lacking either.
    #[test]
    fn compute_limits_never_alias_in_keys_or_warm_names() {
        let with = |caps: DeviceCapabilities| HostIdentity::of(&caps);
        let base = test_support::caps(1);
        let hosts = [
            with(base),
            with(DeviceCapabilities { compute_full_subgroups: true, ..base }),
            with(DeviceCapabilities { compute_full_subgroups: true, max_compute_shared_memory_size: 49_152, ..base }),
            with(DeviceCapabilities { compute_full_subgroups: true, max_compute_shared_memory_size: 65_536, ..base }),
            with(DeviceCapabilities { compute_full_subgroups: true, max_compute_work_group_size: [1024, 1024, 64], ..base }),
            with(DeviceCapabilities { compute_full_subgroups: true, max_compute_work_group_invocations: 1024, ..base }),
            with(DeviceCapabilities { compute_full_subgroups: true, mesh_full_subgroups: true, ..base }),
            with(DeviceCapabilities { compute_full_subgroups: true, mesh_full_subgroups: true, max_mesh_shared_memory_size: 28_672, ..base }),
            with(DeviceCapabilities { compute_full_subgroups: true, mesh_full_subgroups: true, max_mesh_work_group_size: [256, 1, 1], ..base }),
            with(DeviceCapabilities { compute_full_subgroups: true, mesh_full_subgroups: true, max_mesh_work_group_invocations: 256, ..base }),
        ];
        assert_eq!(hosts[0].pins.compute, ComputeLimits::UNKNOWN);
        assert_eq!(hosts[2].pins.compute, ComputeLimits::device(true, 49_152));
        for (i, a) in hosts.iter().enumerate() {
            assert_eq!(vesuvite_shader::v2_options(&p(0).to_options(a)).expect("v2 options").target.compute, a.pins.compute);
            for b in &hosts[i + 1..] {
                assert_ne!(build_hash_hex_for(p(0), a), build_hash_hex_for(p(0), b), "warm alias and warmed name");
                assert_ne!(key_header(p(0), a)[..32], key_header(p(0), b)[..32]);
                assert_ne!(key_header(p(0), a), key_header(p(0), b));
            }
        }
    }

    #[test]
    fn exact_and_nv_observation_records_never_serve_each_other() {
        let container = cs();
        let dir = TempDir::new("float-contract-records");
        let exact = host(1);
        let relaxed = HostIdentity { float: FloatContract::NvObservation, ..exact };
        let (exact_store, relaxed_store) = (rooted(&dir, exact), rooted(&dir, relaxed));
        let a = split(&exact_store, &container, false, false, p(1), test_support::relabeled).unwrap();
        let b = split(&relaxed_store, &container, false, false, p(1), test_support::relabeled).unwrap();
        assert_ne!(a.cache_path.clone().expect("cached"), b.cache_path.clone().expect("cached"));
        let (id_a, id_b) = (a.identity, b.identity);
        assert_eq!(id_a.translation.options.float, FloatContract::Exact);
        assert_eq!(id_b.translation.options.float, FloatContract::NvObservation);
        assert_ne!(id_a.header(), id_b.header());
        let record_a = std::fs::read(a.cache_path.unwrap()).unwrap();
        let record_b = std::fs::read(b.cache_path.unwrap()).unwrap();
        let want_a = exact_store.expect_v2(&container, false, false, p(1)).unwrap();
        let want_b = relaxed_store.expect_v2(&container, false, false, p(1)).unwrap();
        assert!(reopen_v2(&record_a, &want_a).is_some() && reopen_v2(&record_b, &want_b).is_some());
        assert!(reopen_v2(&record_a, &want_b).is_none(), "an exact record is never served as relaxed");
        assert!(reopen_v2(&record_b, &want_a).is_none(), "a relaxed record is never served as exact");
    }

    #[test]
    fn host_identity_selects_robust_ssbo_loads_from_device_caps() {
        assert!(!HostIdentity::of(&DeviceCapabilities::default()).robust_ssbo_loads, "no device");
        let off = DeviceCapabilities { pipeline_robustness_ssbo2: false, ..test_support::caps(1) };
        let on = DeviceCapabilities { pipeline_robustness_ssbo2: true, ..test_support::caps(1) };
        assert!(!HostIdentity::of(&off).robust_ssbo_loads);
        assert!(HostIdentity::of(&on).robust_ssbo_loads);
    }

    #[test]
    fn v2_options_carry_robust_ssbo_loads() {
        let off = HostIdentity::of(&DeviceCapabilities { pipeline_robustness_ssbo2: false, ..test_support::caps(1) });
        let on = HostIdentity::of(&DeviceCapabilities { pipeline_robustness_ssbo2: true, ..test_support::caps(1) });
        for (h, want) in [(off, false), (on, true)] {
            assert_eq!(p(0).to_options(&h).robust_ssbo_loads, want);
            assert_eq!(vesuvite_shader::v2_options(&p(0).to_options(&h)).expect("v2 options").robust_ssbo_loads, want);
        }
    }

    #[test]
    fn robust_ssbo_loads_never_alias_in_keys_or_warm_names() {
        let off = HostIdentity::of(&DeviceCapabilities { pipeline_robustness_ssbo2: false, ..test_support::caps(1) });
        let on = HostIdentity::of(&DeviceCapabilities { pipeline_robustness_ssbo2: true, ..test_support::caps(1) });
        for (a, b) in [(off, on), (on, off)] {
            for bits in [0x00, 0x3f] {
                let profile = p(bits);
                assert_ne!(build_for(profile, &a), build_for(profile, &b));
                assert_ne!(build_hash_hex_for(profile, &a), build_hash_hex_for(profile, &b), "warm alias and warmed name");
                let (hdr_a, hdr_b) = (key_header(profile, &a), key_header(profile, &b));
                assert_ne!(hdr_a, hdr_b);
                assert_ne!(hdr_a[..32], hdr_b[..32]);
                assert_eq!(hdr_a[45], u8::from(a.robust_ssbo_loads), "after uniform_cf, derivatives and the float tag");
                assert_eq!(hdr_b[45], u8::from(b.robust_ssbo_loads));
            }
        }
    }

    #[test]
    fn robust_ssbo_loads_records_never_serve_each_other() {
        let container = cs();
        let dir = TempDir::new("robust-ssbo-loads-records");
        let off = HostIdentity::of(&DeviceCapabilities { pipeline_robustness_ssbo2: false, ..test_support::caps(1) });
        let on = HostIdentity::of(&DeviceCapabilities { pipeline_robustness_ssbo2: true, ..test_support::caps(1) });
        let (off_store, on_store) = (rooted(&dir, off), rooted(&dir, on));
        let a = split(&off_store, &container, false, false, p(1), test_support::relabeled).unwrap();
        let b = split(&on_store, &container, false, false, p(1), test_support::relabeled).unwrap();
        let path_a = a.cache_path.clone().expect("cached");
        let path_b = b.cache_path.clone().expect("cached");
        assert_ne!(path_a, path_b);
        let (id_a, id_b) = (a.identity, b.identity);
        assert!(!id_a.translation.options.robust_ssbo_loads);
        assert!(id_b.translation.options.robust_ssbo_loads);
        assert_ne!(id_a.header(), id_b.header());

        // Each store hits its own cached entry without invoking the translator.
        let hit_a = split(&rooted(&dir, off), &container, false, false, p(1), test_support::refusing).unwrap();
        let hit_b = split(&rooted(&dir, on), &container, false, false, p(1), test_support::refusing).unwrap();
        assert_eq!(hit_a.cache_path.as_ref(), Some(&path_a));
        assert_eq!(hit_b.cache_path.as_ref(), Some(&path_b));

        // ExpectV2 fails closed in both directions on decoded records and direct path reads.
        let record_a = std::fs::read(&path_a).unwrap();
        let record_b = std::fs::read(&path_b).unwrap();
        let want_a = off_store.expect_v2(&container, false, false, p(1)).unwrap();
        let want_b = on_store.expect_v2(&container, false, false, p(1)).unwrap();
        assert!(!want_a.options.robust_ssbo_loads && want_b.options.robust_ssbo_loads);
        assert!(reopen_v2(&record_a, &want_a).is_some() && reopen_v2(&record_b, &want_b).is_some());
        assert!(reopen_v2(&record_a, &want_b).is_none(), "robust=false record is never served when robust=true is expected");
        assert!(reopen_v2(&record_b, &want_a).is_none(), "robust=true record is never served when robust=false is expected");
        assert!(read_spirv_bytes_from_path(&path_a, &want_b).is_none());
        assert!(read_spirv_bytes_from_path(&path_b, &want_a).is_none());

        // Overwriting a slot with the opposite record is rejected and retranslated without crediting a hit.
        for (target_host, target_path, wrong_record) in [(off, &path_a, &record_b), (on, &path_b, &record_a)] {
            std::fs::write(target_path, wrong_record).unwrap();
            let before = calls();
            let check = rooted(&dir, target_host);
            let got = split(&check, &container, false, false, p(1), test_support::relabeled).unwrap();
            assert_eq!(check.counts(), (0, 1), "mismatched record never credits a hit");
            assert_eq!(calls(), before + 1);
            assert_eq!(got.identity.translation.options.robust_ssbo_loads, target_host.robust_ssbo_loads);
            assert_ne!(std::fs::read(target_path).unwrap(), *wrong_record);
        }

        // Fresh translation with a flipped robust_ssbo_loads identity is also refused by ExpectV2.
        let flipped: Translator = |c, opts| {
            let mut s = test_support::relabeled(c, opts)?;
            if let Some(id) = &mut s.translation_identity {
                id.options.robust_ssbo_loads = !id.options.robust_ssbo_loads;
            }
            Ok(s)
        };
        for h in [off, on] {
            let fresh_dir = TempDir::new("robust-ssbo-loads-flipped");
            let fresh = rooted(&fresh_dir, h);
            assert!(split(&fresh, &container, false, false, p(1), flipped).is_err());
        }
    }

    fn w14_host(bits: u8) -> HostIdentity {
        HostIdentity::of(&DeviceCapabilities {
            zero_init_workgroup_memory: bits & 1 != 0,
            host_isa_rdna2_aco: bits & 2 != 0,
            float_controls_32_only: bits & 4 != 0,
            ..test_support::caps(1)
        })
    }

    fn w14_bits(h: &HostIdentity) -> [bool; 3] {
        [h.zero_init_workgroup_memory, h.host_isa_rdna2_aco, h.float_controls_32_only]
    }

    #[test]
    fn host_identity_maps_w14_flags_from_device_caps() {
        let none = HostIdentity::of(&DeviceCapabilities::default());
        assert_eq!(w14_bits(&none), [false; 3], "no device");
        assert_eq!(w14_bits(&host(1)), [false; 3], "caps default off");
        for bits in 0..8u8 {
            let want = [bits & 1 != 0, bits & 2 != 0, bits & 4 != 0];
            let h = w14_host(bits);
            assert_eq!(w14_bits(&h), want, "bits {bits:#x}");
            assert_eq!((h.pins, h.float, h.robust_ssbo_loads), (host(1).pins, host(1).float, host(1).robust_ssbo_loads));
        }
    }

    #[test]
    fn v2_options_carry_w14_flags() {
        for bits in 0..8u8 {
            let h = w14_host(bits);
            let want = w14_bits(&h);
            let o = p(0).to_options(&h);
            assert_eq!([o.zero_init_workgroup_memory, o.host_isa_rdna2_aco, o.float_controls_32_only], want);
            let t = vesuvite_shader::v2_options(&o).expect("v2 options").target;
            assert_eq!([t.zero_init_workgroup_memory, t.host_isa_rdna2_aco, t.float_controls_32_only], want, "bits {bits:#x}");
        }
    }

    #[test]
    fn w14_flags_never_alias_in_keys_or_warm_names() {
        for profile in [p(0x00), p(0x3f)] {
            let mut builds = HashSet::new();
            let mut hexes = HashSet::new();
            let mut headers = HashSet::new();
            for bits in 0..8u8 {
                let h = w14_host(bits);
                let hdr = key_header(profile, &h);
                assert_eq!(hdr[KEYED_V2 - 3..KEYED_V2], w14_bits(&h).map(u8::from), "w14 bytes before the interface");
                assert_eq!(hdr[45], u8::from(h.robust_ssbo_loads), "robust byte offset preserved");
                assert!(builds.insert(build_for(profile, &h)), "build_for bits {bits:#x}");
                assert!(hexes.insert(build_hash_hex_for(profile, &h)), "warm name bits {bits:#x}");
                assert!(headers.insert(hdr[..32].to_vec()), "header digest bits {bits:#x}");
                for flip in [1u8, 2, 4] {
                    let other = w14_host(bits ^ flip);
                    assert_ne!(build_for(profile, &h), build_for(profile, &other));
                    assert_ne!(key_header(profile, &h), key_header(profile, &other));
                }
            }
        }
    }

    #[test]
    fn w14_flag_records_never_serve_each_other() {
        let container = cs();
        let dir = TempDir::new("w14-flag-records");
        let hosts: Vec<HostIdentity> = (0..8u8).map(w14_host).collect();
        let mut paths = Vec::new();
        let mut records = Vec::new();
        let mut wants = Vec::new();
        for &h in &hosts {
            let store = rooted(&dir, h);
            let got = split(&store, &container, false, false, p(1), test_support::relabeled).unwrap();
            let o = &got.identity.translation.options.target;
            assert_eq!([o.zero_init_workgroup_memory, o.host_isa_rdna2_aco, o.float_controls_32_only], w14_bits(&h));
            let path = got.cache_path.clone().expect("cached");
            let hit = split(&rooted(&dir, h), &container, false, false, p(1), test_support::refusing).unwrap();
            assert_eq!(hit.cache_path.as_ref(), Some(&path), "own entry hits without translating");
            records.push(std::fs::read(&path).unwrap());
            wants.push(store.expect_v2(&container, false, false, p(1)).unwrap());
            paths.push(path);
        }
        for i in 0..hosts.len() {
            for j in 0..hosts.len() {
                let served = reopen_v2(&records[i], &wants[j]).is_some();
                assert_eq!(served, i == j, "record {i:#x} vs expected {j:#x}");
                assert_eq!(read_spirv_bytes_from_path(&paths[i], &wants[j]).is_some(), i == j);
                if i != j {
                    assert_ne!(paths[i], paths[j]);
                }
            }
        }
    }

    #[test]
    fn insertion_order_does_not_change_slots_or_hits() {
        let container = cs();
        for (a, b) in [(0x05, 0x07), (0x00, 0x3f), (0x08, 0x10)] {
            let mut seen: Option<HashMap<u8, PathBuf>> = None;
            for order in [[a, b], [b, a]] {
                let dir = TempDir::new("k2-order");
                let store = rooted(&dir, host(1));
                let mut paths = HashMap::new();
                for bits in order {
                    let got = split(&store, &container, false, false, p(bits), vesuvite_shader::translate_selected).expect("cold v2");
                    let path = got.cache_path.expect("cached");
                    assert!(path.starts_with(ProfileCacheStore::profile_dir(&dir.0, p(bits))));
                    paths.insert(bits, path.strip_prefix(&dir.0).unwrap().to_path_buf());
                }
                assert_eq!(store.counts(), (0, 2), "{order:02x?}");
                for bits in order {
                    let got = split(&store, &container, false, false, p(bits), test_support::refusing)
                        .expect("warm hit, the translator never runs");
                    assert_eq!(got.cache_path.unwrap().strip_prefix(&dir.0).unwrap(), paths[&bits]);
                }
                assert_eq!(store.counts(), (2, 2), "{order:02x?}");
                match &seen {
                    None => seen = Some(paths),
                    Some(prev) => assert_eq!(prev, &paths, "slots do not depend on insertion order"),
                }
            }
        }
    }

    /// A quad variant that translates but cannot be stored is served from memory; a refusal stays a refusal.
    #[test]
    fn failed_quad_store_keeps_the_translation_in_memory() {
        let (container, profile) = (ps(), p(0));
        let dir = TempDir::new("quad-store-fails");
        let store = rooted(&dir, host(1));
        let plain = split(&store, &container, false, false, profile, test_support::fixture).expect("plain");
        assert!(plain.cache_path.is_some(), "the plain entry is stored and readable");
        let stored = split(&store, &container, true, false, profile, test_support::fixture).expect("quad");
        let quad_path = stored.cache_path.clone().expect("quad stored");
        std::fs::remove_file(&quad_path).unwrap();
        std::fs::create_dir_all(quad_path.join("blocker")).unwrap();
        let before = calls();
        let kept = split(&store, &container, true, false, profile, test_support::fixture)
            .unwrap_or_else(|e| panic!("a failed publish must not lose the translation: {e}"));
        assert_eq!(calls(), before + 1, "translated once, not again for the failed store");
        assert!(kept.cache_path.is_none(), "served from memory");
        assert_eq!(&kept.bytes[..], &stored.bytes[..]);
        assert_eq!(kept.identity, stored.identity);
        let warm = split(&store, &container, false, false, profile, test_support::fixture).expect("plain again");
        assert_eq!(warm.cache_path, plain.cache_path, "the plain entry is untouched");
        let refused = split(&store, &container, true, false, profile, test_support::refusing);
        assert!(refused.is_err(), "a refused translation is never served");
    }

    #[test]
    fn changed_driver_policy_or_uuid_misses_and_never_credits_a_hit() {
        let container = cs();
        let profile = p(0);
        let base_caps = test_support::caps(1);
        let h0 = HostIdentity::of(&base_caps);
        let dir = TempDir::new("k2-host-change");
        let original =
            split(&rooted(&dir, h0), &container, false, false, profile, test_support::fixture).expect("cold v2");
        let path0 = original.cache_path.expect("cached");
        let record0 = std::fs::read(&path0).unwrap();
        for what in ["driver_version", "driver_id", "device_uuid", "pipeline_cache_uuid"] {
            let mut caps = base_caps;
            match what {
                "driver_version" => caps.driver_version += 1,
                "driver_id" => caps.driver_id += 1,
                "device_uuid" => caps.device_uuid[0] ^= 1,
                _ => caps.pipeline_cache_uuid[0] ^= 1,
            }
            let h = HostIdentity::of(&caps);
            assert_ne!(
                build_hash_hex_for(profile, &h),
                build_hash_hex_for(profile, &h0),
                "{what} moves the V2 namespace"
            );
            let before = calls();
            let store = rooted(&dir, h);
            let got = split(&store, &container, false, false, profile, test_support::fixture).expect("miss");
            assert_eq!(store.counts(), (0, 1), "{what}: never a hit");
            assert_eq!(calls(), before + 1);
            let path = got.cache_path.expect("cached");
            assert_ne!(path, path0, "{what}");
            std::fs::write(&path, &record0).unwrap();
            let expect = store.expect_v2(&container, false, false, profile).unwrap();
            assert!(read_spirv_bytes_from_path(&path, &expect).is_none(), "{what}: copied record refused");
            let again = rooted(&dir, h);
            split(&again, &container, false, false, profile, test_support::fixture).expect("retranslated");
            assert_eq!(again.counts(), (0, 1), "{what}: the copied record is never credited");
            assert_eq!(calls(), before + 2);
            assert_ne!(std::fs::read(&path).unwrap(), record0, "{what}: replaced by this host's record");
        }

        let expect = rooted(&dir, h0).expect_v2(&container, false, false, profile).unwrap();
        assert!(reopen_v2(&record0, &expect).is_some(), "control: the record is this host's");
        let hl = header_len(&record0);
        let mut identity = CacheIdentity::decode(&record0[8..hl]).unwrap();
        identity.policy_revision += 1;
        let header = identity.header();
        let other_policy = framed(&header, header.len(), &record0[hl..]);
        assert!(reopen_v2(&other_policy, &expect).is_none(), "another policy revision is refused");

        let fp = DeviceCapabilities { shader_float16: true, float16_controls: true, ftz32: true, preserve32: true, ..base_caps };
        let all = Certified { half: true, ftz32: true, preserve32: true };
        assert_eq!(certify_with(&fp, &[], false), all, "allow by caps");
        assert_eq!(certify_with(&fp, &[], true), Certified { half: false, ..all }, "VSV_FORCE_SW_F16 drops native half only");
        assert_eq!(certify_with(&base_caps, &[], false), Certified::default(), "no exposed control: no bit");
        let row = DenyRow {
            vendor_id: fp.vendor_id,
            driver_id: fp.driver_id,
            min_version: fp.driver_version,
            max_version_excl: fp.driver_version + 1,
            bits: Certified { half: true, ftz32: false, preserve32: true },
        };
        assert_eq!(certify_with(&fp, &[row], false), Certified { half: false, ftz32: true, preserve32: false }, "a row denies only its bits");
        for miss in [
            DenyRow { vendor_id: row.vendor_id + 1, ..row },
            DenyRow { driver_id: row.driver_id + 1, ..row },
            DenyRow { min_version: row.max_version_excl, ..row },
        ] {
            assert_eq!(certify_with(&fp, &[miss], false), all, "{miss:?}");
        }
        let no_half = DeviceCapabilities { float16_controls: false, ..fp };
        assert_eq!(certify_with(&no_half, &[], false), Certified { half: false, ..all });
        let fp = DeviceCapabilities { shader_maximal_reconvergence: true, shader_quad_control: true, ..fp };
        let c = certify(&fp);
        let live = SpirvProfile::from_caps_and_heap(fp, true);
        assert_eq!(live, SpirvProfile::new(true, true, true, c.half, c.ftz32, c.preserve32), "the live profile is certify()'s");
        assert_eq!(SpirvProfile::new(true, true, true, true, true, true).key_byte(), 0x3f, "every certified bit moves the slot");
        let bare = DeviceCapabilities { shader_maximal_reconvergence: true, shader_quad_control: true, ..base_caps };
        assert_eq!(SpirvProfile::from_caps_and_heap(bare, true).key_byte(), 0x07);
    }

    /// The caps `publish_capability_facts` derives from the live vulkaninfo of each device.
    fn rtx4090_620_85() -> DeviceCapabilities {
        DeviceCapabilities {
            vendor_id: 0x10de,
            driver_id: 4,
            driver_version: 2_601_861_248,
            shader_float16: true,
            float16_controls: true,
            ftz32: false,
            preserve32: false,
            ..test_support::caps(1)
        }
    }

    fn radv_gfx1036_26_3_1() -> DeviceCapabilities {
        DeviceCapabilities {
            vendor_id: 0x1002,
            driver_id: 3,
            driver_version: 109_064_193,
            shader_float16: true,
            float16_controls: false,
            ftz32: true,
            preserve32: true,
            ..test_support::caps(2)
        }
    }

    #[test]
    fn live_devices_get_exactly_their_exposed_float_bits() {
        let nv = rtx4090_620_85();
        let radv = radv_gfx1036_26_3_1();
        assert_eq!(certify_with(&nv, DENYLIST, false), Certified { half: true, ftz32: false, preserve32: false });
        assert_eq!(certify_with(&radv, DENYLIST, false), Certified { half: false, ftz32: true, preserve32: true });
        assert_eq!(certify_with(&nv, DENYLIST, true), Certified::default(), "VSV_FORCE_SW_F16 on NV: software half");
        assert_eq!(certify_with(&radv, DENYLIST, true), certify_with(&radv, DENYLIST, false), "RADV has no native half to drop");
    }

    #[test]
    fn denylist_rows_are_bounded_and_deny_something() {
        for row in DENYLIST {
            assert!(row.min_version < row.max_version_excl && row.max_version_excl != u32::MAX, "{row:?}");
            assert_ne!(row.bits, Certified::default(), "{row:?}: an empty row denies nothing");
        }
    }

    #[test]
    fn float_bits_land_in_their_own_profile_slots() {
        for (caps, bits) in [(rtx4090_620_85(), 0x08), (radv_gfx1036_26_3_1(), 0x30)] {
            let caps = DeviceCapabilities { shader_maximal_reconvergence: true, shader_quad_control: true, ..caps };
            let c = certify_with(&caps, DENYLIST, false);
            let certified = SpirvProfile::new(true, true, true, c.half, c.ftz32, c.preserve32);
            assert_eq!(certified.key_byte(), 0x07 | bits);
            let software = SpirvProfile::new(true, true, true, false, false, false);
            assert_ne!(certified.slot(), software.slot());
            let h = HostIdentity::of(&caps);
            assert_ne!(
                build_hash_hex_for(certified, &h),
                build_hash_hex_for(software, &h),
                "p07 and certified blobs never share a namespace"
            );
        }
    }

    #[test]
    fn float16_module_is_refused_without_native_half() {
        let declared: std::collections::BTreeSet<u32> = [9].into();
        let features = ShaderFeatures::default();
        assert_eq!(features.admit(&declared, false), Err("Float16 without the profile's native half"));
        assert_eq!(features.admit(&declared, true), Ok(()));
        assert_eq!(features.admit(&[].into(), false), Ok(()), "no Float16, no profile requirement");
    }

    #[test]
    fn alias_namespace_differs_per_profile_device_and_refusal() {
        let mut all = HashSet::new();
        for bits in (0u8..64).filter(|b| V2Profile::from_bits(*b).is_some()) {
            for h in [host(1), host(2)] {
                let v2 = build_hash_hex_for(p(bits), &h);
                assert!(all.insert(v2));
                assert_eq!(build_hash_hex_under(ActiveConfig::Ok, p(bits), &h), v2);
            }
        }
        assert_eq!(all.len(), 2 * 48);
        let no_device = config_for(None);
        let no_null = config_for(Some(&DeviceCapabilities { null_descriptor: false, ..test_support::caps(1) }));
        let mut refused = HashSet::new();
        for config in [no_device, no_null] {
            let ActiveConfig::Refused(reason) = config else { panic!("{config:?} must refuse") };
            for h in [host(1), host(2)] {
                let hex = refused_hash_hex(reason, &h);
                assert_eq!(build_hash_hex_under(config, p(0), &h), hex);
                assert_eq!(build_hash_hex_under(config, p(0x3f), &h), hex);
                assert!(!all.contains(hex), "a refusal namespace never matches a compiler's");
                assert!(refused.insert(hex));
            }
        }
    }

    #[test]
    fn same_input_variants_never_share_records() {
        let container = ps();
        let dir = TempDir::new("k2-variants");
        let w32 = HostIdentity::of(&DeviceCapabilities { max_wave_size: 32, ..test_support::caps(1) });
        let w64 = HostIdentity::of(&DeviceCapabilities { max_wave_size: 64, ..test_support::caps(1) });
        assert_ne!(build_hash_hex_for(p(0), &w32), build_hash_hex_for(p(0), &w64));
        assert_ne!(key_header(p(0), &w32), key_header(p(0), &w64));

        let store = rooted(&dir, w32);
        let mut paths = HashSet::new();
        let mut identities = Vec::new();
        for (quad, dual_src) in [(false, false), (true, false), (false, true), (true, true)] {
            let got = split(&store, &container, quad, dual_src, p(1), test_support::relabeled)
                .unwrap_or_else(|e| panic!("v2 ps quad={quad} dual={dual_src}: {e}"));
            assert!(paths.insert(got.cache_path.expect("cached")));
            let identity = got.identity;
            let o = identity.translation.options;
            assert_eq!((o.quad_mask, o.dual_src_blend), (quad, dual_src));
            identities.push(identity);
        }
        for (i, a) in identities.iter().enumerate() {
            for b in &identities[i + 1..] {
                assert_ne!(a.header(), b.header());
                assert!(b.reopen(&a.header()).is_none(), "no record of one variant reopens as another");
            }
        }

        let plain = split(&store, &container, false, false, p(1), test_support::relabeled).unwrap();
        let record = std::fs::read(plain.cache_path.unwrap()).unwrap();
        let expect = store.expect_v2(&container, false, false, p(1)).unwrap();
        assert!(reopen_v2(&record, &expect).is_some());
        let hl = header_len(&record);
        let base = CacheIdentity::decode(&record[8..hl]).unwrap();
        let mut gs = base.clone();
        gs.translation.execution.stage = HwStage::Gs;
        let mut wide = base.clone();
        wide.translation.execution.effective = Width::W64;
        let mut quad = base.clone();
        quad.translation.options.quad_mask = true;
        for (what, identity) in [("stage", &gs), ("effective width", &wide), ("quad_mask", &quad)] {
            let header = identity.header();
            assert_ne!(header, base.header(), "{what}");
            let body = [&header[..], &record[hl..]].concat();
            assert!(base.reopen(&body).is_none(), "{what}: another identity's record");
        }
        for (what, identity) in [("stage", gs), ("quad_mask", quad)] {
            let header = identity.header();
            let forged = framed(&header, header.len(), &record[hl..]);
            assert!(reopen_v2(&forged, &expect).is_none(), "{what}: never served for this request");
        }
    }

    #[test]
    fn untagged_vsp2_is_never_accepted_as_v2() {
        let container = cs();
        let dir = TempDir::new("k2-untagged");
        let store = rooted(&dir, host(1));
        let v2 = split(&store, &container, false, false, p(0), test_support::fixture).expect("v2");
        let record = std::fs::read(v2.cache_path.as_ref().unwrap()).unwrap();
        let expect = store.expect_v2(&container, false, false, p(0)).unwrap();
        assert!(reopen_v2(&record, &expect).is_some(), "control");
        let hl = header_len(&record);
        let untagged = &record[hl..];
        assert_eq!(&untagged[..4], SPIRV_MAGIC);
        assert!(decode_spirv_split(untagged).is_some(), "a valid bare VSP4 body");
        assert!(reopen_v2(untagged, &expect).is_none(), "a bare body is never v2");
        let path = temp_entry("untagged-v2", untagged);
        assert!(read_spirv_bytes_from_path(&path, &expect).is_none());
        let tagged = temp_entry("tagged-v2", &record);
        assert!(read_spirv_bytes_from_path(&tagged, &expect).is_some());
        for p in [path, tagged] {
            let _ = std::fs::remove_file(p);
        }

        let header = &record[8..hl];
        let body = &record[hl..];
        assert!(reopen_v2(&framed(header, header.len() - 1, body), &expect).is_none(), "header length short");
        assert!(reopen_v2(&framed(header, header.len() + 1, body), &expect).is_none(), "header length long");
        let extra = [header, &[0][..]].concat();
        assert!(reopen_v2(&framed(&extra, extra.len(), body), &expect).is_none(), "extra header byte");
        let cut = &header[..header.len() - 1];
        assert!(reopen_v2(&framed(cut, cut.len(), body), &expect).is_none(), "truncated header");
        // 100 lies in the digest of the interface's numbers. The dims behind it say what the console had, which no request names.
        for at in [0, 4, 5, 13, 20, 100, header.len() - 1] {
            let mut flipped = header.to_vec();
            flipped[at] ^= 0x40;
            assert!(reopen_v2(&framed(&flipped, flipped.len(), body), &expect).is_none(), "flipped header byte {at}");
        }
        assert!(reopen_v2(&record[..record.len() - 1], &expect).is_none(), "body cut short");
        assert!(reopen_v2(&[&record[..], &[0][..]].concat(), &expect).is_none(), "trailing byte");
        assert!(reopen_v2(&record[..7], &expect).is_none());
    }

    #[test]
    fn payload_must_match_identity_before_a_hit() {
        let container = cs();
        let dir = TempDir::new("k2-payload");
        let h = host(1);
        let cold = split(&rooted(&dir, h), &container, false, false, p(0), test_support::fixture).expect("cold v2");
        let path = cold.cache_path.clone().unwrap();
        let record = std::fs::read(&path).unwrap();
        let expect = rooted(&dir, h).expect_v2(&container, false, false, p(0)).unwrap();

        let control = rooted(&dir, h);
        let before = calls();
        let hit = split(&control, &container, false, false, p(0), test_support::fixture).expect("control");
        assert_eq!(control.counts(), (1, 0), "the untouched record hits");
        assert_eq!(calls(), before);
        assert_eq!(&hit.bytes[..], &cold.bytes[..]);

        type Mutation = fn(&mut SpirvShader);
        let mutations: [(&str, Mutation); 7] = [
            ("LocalSize", |s| {
                let at = find_op(&s.spirv, 16, Some((2, 17)));
                s.spirv[at + 3] = 32;
            }),
            ("MaximallyReconvergesKHR added", |s| insert_mode(&mut s.spirv, &[6023])),
            ("execution model", |s| {
                let at = find_op(&s.spirv, 15, None);
                s.spirv[at + 1] = 0;
            }),
            ("entry renamed main2", |s| {
                let at = find_op(&s.spirv, 15, None);
                s.spirv[at + 4] = u32::from_le_bytes(*b"2\0\0\0");
            }),
            ("DenormFlushToZero 32 without ftz32", |s| insert_mode(&mut s.spirv, &[4460, 32])),
            ("required_subgroup_size", |s| s.required_subgroup_size = Some(32)),
            ("decoded stage", |s| s.stage = HwStage::Ps),
        ];
        for (what, mutate) in mutations {
            rewrite_v2(&path, mutate);
            assert!(read_spirv_bytes_from_path(&path, &expect).is_none(), "{what}: refused on read");
            let store = rooted(&dir, h);
            let before = calls();
            let got = split(&store, &container, false, false, p(0), test_support::fixture)
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(store.counts(), (0, 1), "{what}: a miss, never a hit");
            assert_eq!(calls(), before + 1, "{what}: translated afresh by v2");
            assert_eq!(&got.bytes[..], &cold.bytes[..], "{what}");
            assert_eq!(std::fs::read(&path).unwrap(), record, "{what}: the bad entry was replaced");
        }

        let words = words_of(&cold.bytes).unwrap();
        let mut with_mode = words.clone();
        insert_mode(&mut with_mode, &[6023]);
        insert_preamble(&mut with_mode, Some("SPV_KHR_maximal_reconvergence"), None);
        let mut maximal = cold.identity.clone();
        maximal.translation.execution.maximal = true;
        let shader = SpirvShader { spirv: with_mode.clone(), ..cold.shader.clone() };
        let features = ShaderFeatures::default();
        assert_eq!(verify_payload(&with_mode, &shader, &maximal, features), Ok(()), "a maximal identity with its mode");
        assert_eq!(verify_payload(&words, &cold.shader, &maximal, features), Err("MaximallyReconvergesKHR"), "mode dropped");
    }

    /// A module whose identity and modes check out but which spirv-val rejects (a type declared after the functions).
    fn rejected_by_spirv_val(_: &[u8], o: &SpirvOptions) -> Result<Selected, SelectError> {
        test_support::count();
        test_support::fixture_v2(o, |s| s.translated.shader.spirv.extend([(2 << 16) | 19, 5]))
    }

    #[test]
    fn required_validation_refuses_a_cached_module_spirv_val_rejects() {
        let container = cs();
        let dir = TempDir::new("f415-rejected");
        let h = host(1);
        let skip = rooted(&dir, h).with_validation(Validation::Skip);
        let cold = split(&skip, &container, false, false, p(0), rejected_by_spirv_val).expect("skip stores it");
        let path = cold.cache_path.clone().unwrap();
        let skip_expect = skip.expect_v2(&container, false, false, p(0)).unwrap();
        assert!(read_spirv_bytes_from_path(&path, &skip_expect).is_some(), "skip reads it");
        let again = rooted(&dir, h).with_validation(Validation::Skip);
        split(&again, &container, false, false, p(0), rejected_by_spirv_val).expect("skip hits it");
        assert_eq!(again.counts(), (1, 0));

        let required = rooted(&dir, h).with_validation(Validation::Required);
        let expect = required.expect_v2(&container, false, false, p(0)).unwrap();
        assert!(read_spirv_bytes_from_path(&path, &expect).is_none(), "the direct read refuses");
        let err = split(&required, &container, false, false, p(0), rejected_by_spirv_val).err().expect("refused");
        assert!(err.contains("refused by spirv-val"), "{err}");
        assert_eq!(required.counts(), (0, 0), "never a hit");
        assert!(read_spirv_bytes_from_path(&path, &skip_expect).is_none(), "the rejected entry is not kept");

        let fresh = split(&required, &container, false, false, p(0), test_support::fixture).expect("a valid module replaces it");
        assert_eq!(required.counts(), (0, 1));
        assert!(read_spirv_bytes_from_path(&path, &expect).is_some());
        assert!(fresh.cache_path.is_some());
    }

    #[test]
    fn required_validation_admits_a_cached_module_spirv_val_accepts() {
        let container = cs();
        let dir = TempDir::new("f415-valid");
        let h = host(1);
        let skip = rooted(&dir, h).with_validation(Validation::Skip);
        let cold = split(&skip, &container, false, false, p(0), test_support::fixture).expect("skip stores it");
        let required = rooted(&dir, h).with_validation(Validation::Required);
        let before = calls();
        let hit = split(&required, &container, false, false, p(0), test_support::fixture).expect("admitted");
        assert_eq!(required.counts(), (1, 0), "a hit");
        assert_eq!(calls(), before, "not translated again");
        assert_eq!(&hit.bytes[..], &cold.bytes[..]);
        let expect = required.expect_v2(&container, false, false, p(0)).unwrap();
        assert!(read_spirv_bytes_from_path(&cold.cache_path.unwrap(), &expect).is_some());
    }

    fn other_identity(_: &[u8], o: &SpirvOptions) -> Result<Selected, SelectError> {
        test_support::count();
        test_support::fixture_v2(o, |s| s.translation_identity.as_mut().unwrap().entry_point = "other")
    }

    fn other_payload(_: &[u8], o: &SpirvOptions) -> Result<Selected, SelectError> {
        test_support::count();
        test_support::fixture_v2(o, |s| {
            let words = &mut s.translated.shader.spirv;
            let at = find_op(words, 15, None);
            words[at + 4] = u32::from_le_bytes(*b"2\0\0\0");
        })
    }

    /// The v2 compute fixture with derivatives over linear groups of four, as `modes.rs` emits them.
    fn linear_derivatives(_: &[u8], o: &SpirvOptions) -> Result<Selected, SelectError> {
        test_support::count();
        test_support::fixture_v2(o, |s| {
            let words = &mut s.translated.shader.spirv;
            insert_mode(words, &[5290]);
            insert_preamble(words, Some("SPV_KHR_compute_shader_derivatives"), Some(5350));
            s.translation_identity.as_mut().unwrap().execution.quad_derivatives = true;
        })
    }

    fn quads_derivatives(_: &[u8], o: &SpirvOptions) -> Result<Selected, SelectError> {
        test_support::count();
        test_support::fixture_v2(o, |s| {
            let words = &mut s.translated.shader.spirv;
            insert_mode(words, &[5289]);
            insert_preamble(words, Some("SPV_KHR_compute_shader_derivatives"), Some(5288));
            s.translation_identity.as_mut().unwrap().execution.quad_derivatives = true;
        })
    }

    #[test]
    fn f365_compute_derivative_modes_survive_fresh_reopen_and_reload() {
        let container = cs();
        let dir = TempDir::new("f365-linear");
        let h = host(1);
        let cold = split(&rooted(&dir, h), &container, false, false, p(0), linear_derivatives).expect("fresh");
        assert!(cold.identity.translation.execution.quad_derivatives);
        let path = cold.cache_path.clone().expect("stored");
        let warm = rooted(&dir, h);
        let before = calls();
        let hit = split(&warm, &container, false, false, p(0), linear_derivatives).expect("reopened");
        assert_eq!((warm.counts(), calls()), ((1, 0), before), "served from the cache, not translated");
        assert_eq!(&hit.bytes[..], &cold.bytes[..]);
        let expect = warm.expect_v2(&container, false, false, p(0)).unwrap();
        let reloaded = read_spirv_bytes_from_path(&path, &expect).expect("released and reloaded");
        assert_eq!(&reloaded[..], &cold.bytes[..]);

        let dir = TempDir::new("f365-quads");
        let err = split(&rooted(&dir, h), &container, false, false, p(0), quads_derivatives).err().expect("5289");
        assert!(err.contains("DerivativeGroupQuadsKHR"), "{err}");
        assert!(entries(&dir.0).is_empty(), "a refused module is never stored");
    }

    fn with_capability<const CAP: u32>(_: &[u8], o: &SpirvOptions) -> Result<Selected, SelectError> {
        test_support::count();
        let extension = (CAP == 5284).then_some("SPV_KHR_fragment_shader_barycentric");
        test_support::fixture_v2(o, |s| insert_preamble(&mut s.translated.shader.spirv, extension, Some(CAP)))
    }

    #[test]
    fn f370_module_capabilities_need_enabled_device_features() {
        let container = cs();
        let without = host(1);
        let with = HostIdentity::of(&DeviceCapabilities {
            shader_float64: true,
            fragment_shader_barycentric: true,
            ..test_support::caps(1)
        });
        let cases: [(Translator, &str, HostIdentity); 2] = [
            (with_capability::<10>, "shaderFloat64", HostIdentity::of(&DeviceCapabilities { shader_float64: true, ..test_support::caps(1) })),
            (
                with_capability::<5284>,
                "fragmentShaderBarycentric",
                HostIdentity::of(&DeviceCapabilities { fragment_shader_barycentric: true, ..test_support::caps(1) }),
            ),
        ];
        for (translate, feature, only) in cases {
            let dir = TempDir::new("f370-fresh");
            let err = split(&rooted(&dir, without), &container, false, false, p(0), translate).err().expect(feature);
            assert!(err.contains(feature), "{feature}: {err}");
            assert!(entries(&dir.0).is_empty(), "{feature}: never stored");
            let err = split(&ProfileCacheStore::with_host(without), &container, false, false, p(0), translate);
            assert!(err.is_err(), "{feature}: refused uncached too");

            let dir = TempDir::new("f370-warm");
            for enabled in [with, only] {
                let cold = split(&rooted(&dir, enabled), &container, false, false, p(0), translate).expect(feature);
                let path = cold.cache_path.expect("stored");
                let record = std::fs::read(&path).unwrap();
                let lost = rooted(&dir, without).expect_v2(&container, false, false, p(0)).unwrap();
                assert!(reopen_v2(&record, &lost).is_none(), "{feature}: warm entry refused once the feature is off");
                assert!(read_spirv_bytes_from_path(&path, &lost).is_none(), "{feature}: reload refused");
                let kept = rooted(&dir, enabled).expect_v2(&container, false, false, p(0)).unwrap();
                assert!(reopen_v2(&record, &kept).is_some(), "{feature}: control");
            }
            let warm = rooted(&dir, without);
            assert!(split(&warm, &container, false, false, p(0), translate).is_err(), "{feature}: never served warm");
            assert_eq!(warm.counts().0, 0, "{feature}: no hit");
        }
    }

    #[test]
    fn non_main_entry_is_refused_and_never_stored() {
        let container = cs();
        for (what, translate) in [("identity", other_identity as Translator), ("payload", other_payload as Translator)] {
            let dir = TempDir::new("k2-entry");
            let store = rooted(&dir, host(1));
            let refusals = v2_refusals();
            let before = calls();
            let err = split(&store, &container, false, false, p(0), translate).err().expect(what);
            assert!(err.contains("identity") || err.contains("main"), "{what}: {err}");
            assert!(entries(&dir.0).is_empty(), "{what}: nothing stored");
            assert_eq!(calls(), before + 1, "{what}: translated once");
            assert!(v2_refusals() > refusals);
            let uncached = ProfileCacheStore::with_host(host(1));
            assert!(split(&uncached, &container, false, false, p(0), translate).is_err(), "{what}: uncached too");
        }
        let words = vesuvite_shader::v2::fixture_cs_words([64, 1, 1]);
        assert_eq!(scan_entry_modes(&words).map(|s| s.local), Ok(Some([64, 1, 1])));
        let at = find_op(&words, 15, None);
        let mut renamed = words.clone();
        renamed[at + 4] = u32::from_le_bytes(*b"2\0\0\0");
        assert_eq!(scan_entry_modes(&renamed).map(|s| s.name), Ok(b"main2".to_vec()));
        let mut padded = words.clone();
        padded[at + 4] = 0x0100_0000;
        assert_eq!(scan_entry_modes(&padded), Err("literal string padding"));
    }

    #[test]
    fn a_refusal_is_no_entry_and_a_store_asks_once() {
        let container = cs();
        let dir = TempDir::new("k2-refusal");
        let store = rooted(&dir, host(1));
        let uncached = ProfileCacheStore::with_host(host(1));
        let refusals = v2_refusals();
        let before = calls();
        for s in [&store, &store, &uncached] {
            let err = split(s, &container, false, false, p(0), test_support::refusing).err().expect("refused");
            assert!(err.contains("test refusal"), "{err}");
        }
        assert_eq!(calls(), before + 2, "each store asks the compiler once and keeps the reason");
        assert!(v2_refusals() >= refusals + 2);
        assert_eq!(store.kept(&container, false, false, p(0)), Kept::Refused("test refusal"), "the reason, no entry of a shader");
        assert_eq!(store.counts(), (0, 0));
    }

    #[test]
    fn profile_cache_store_isolates_quad_control_profiles() {
        let container = ps();
        let h = host(1);
        for (label, dims) in [("quad-ctrl-dims0", false), ("quad-ctrl-dims1", true)] {
            let p_off = SpirvProfile::new(true, dims, false, false, false, false).under(ShaderInterface::Records { k_high: 0 });
            let p_on = SpirvProfile::new(true, dims, true, false, false, false).under(ShaderInterface::Records { k_high: 0 });
            assert_ne!(p_off.key_byte(), p_on.key_byte());
            assert_ne!(build_hash_hex_for(p_off, &h), build_hash_hex_for(p_on, &h));

            let dir = TempDir::new(label);
            let store = rooted(&dir, h);
            let native_calls = AtomicU64::new(0);
            let compute_native = |_: &[u8]| {
                native_calls.fetch_add(1, Ordering::Relaxed);
                Ok(native())
            };
            let run = |profile| {
                store.spirv_shader_split(&container, false, false, profile, compute_native, vesuvite_shader::translate_selected)
            };

            let a1 = run(p_off).expect("cold miss for quad_control=false");
            assert_eq!(store.counts(), (0, 1));
            assert_eq!(native_calls.load(Ordering::Relaxed), 1);
            let a1_path = a1.cache_path.clone().expect("cached path for quad_control=false");
            assert!(a1_path.starts_with(ProfileCacheStore::profile_dir(&dir.0, p_off)));

            let b1 = run(p_on).expect("cold miss for quad_control=true");
            assert_eq!(store.counts(), (0, 2));
            assert_eq!(native_calls.load(Ordering::Relaxed), 2);
            let b1_path = b1.cache_path.clone().expect("cached path for quad_control=true");
            assert!(b1_path.starts_with(ProfileCacheStore::profile_dir(&dir.0, p_on)));
            assert_ne!(a1_path, b1_path);

            let a2 = run(p_off).expect("warm hit for quad_control=false");
            assert_eq!(store.counts(), (1, 2));
            assert_eq!(native_calls.load(Ordering::Relaxed), 2);
            assert_eq!(a2.cache_path.as_deref(), Some(a1_path.as_path()));

            let b2 = run(p_on).expect("warm hit for quad_control=true");
            assert_eq!(store.counts(), (2, 2));
            assert_eq!(native_calls.load(Ordering::Relaxed), 2);
            assert_eq!(b2.cache_path.as_deref(), Some(b1_path.as_path()));
        }
    }

    #[test]
    fn profile_cache_store_isolates_profiles_across_all_ps_variants() {
        let container = ps();
        let h = host(1);
        let plain = |maximal, heap| SpirvProfile::new(maximal, heap, false, false, false, false).under(ShaderInterface::Records { k_high: 0 });
        let sequences = [
            ("false-true-false-dims0", plain(false, false), plain(true, false)),
            ("true-false-true-dims1", plain(true, true), plain(false, true)),
            ("false-true-false-cross-dims", plain(false, true), plain(true, false)),
            ("true-false-true-cross-dims", plain(true, false), plain(false, true)),
        ];
        let variants = [(false, false), (true, false), (false, true), (true, true)];
        for (label, first, second) in sequences {
            assert_ne!(build_hash_hex_for(first, &h), build_hash_hex_for(second, &h));
            let dir = TempDir::new(label);
            let store = rooted(&dir, h);
            for (quad, dual_src) in variants {
                let native_calls = AtomicU64::new(0);
                let compute_native = |_: &[u8]| {
                    native_calls.fetch_add(1, Ordering::Relaxed);
                    Ok(native())
                };
                let run = |profile| {
                    store.spirv_shader_split(&container, quad, dual_src, profile, compute_native, vesuvite_shader::translate_selected)
                };
                let (hits0, misses0) = store.counts();
                let a1 = run(first).expect("first cold conversion");
                assert_eq!(store.counts(), (hits0, misses0 + 1));
                assert_eq!(native_calls.load(Ordering::Relaxed), 1);
                let a1_path = a1.cache_path.clone().expect("cached path for first profile");
                assert!(a1_path.starts_with(ProfileCacheStore::profile_dir(&dir.0, first)));
                let m = first.v2().maximal_reconvergence();
                assert_eq!(spv_has_maximal_reconvergence(&a1.bytes), (m, m));

                let b1 = run(second).expect("second cold conversion");
                assert_eq!(store.counts(), (hits0, misses0 + 2));
                assert_eq!(native_calls.load(Ordering::Relaxed), 2);
                let b1_path = b1.cache_path.clone().expect("cached path for second profile");
                assert!(b1_path.starts_with(ProfileCacheStore::profile_dir(&dir.0, second)));
                assert_ne!(a1_path, b1_path);
                let m = second.v2().maximal_reconvergence();
                assert_eq!(spv_has_maximal_reconvergence(&b1.bytes), (m, m));
                assert_ne!(&a1.bytes[..], &b1.bytes[..]);

                let a2 = run(first).expect("warm hit for first profile");
                assert_eq!(store.counts(), (hits0 + 1, misses0 + 2));
                assert_eq!(native_calls.load(Ordering::Relaxed), 2);
                assert_eq!(a2.cache_path.as_deref(), Some(a1_path.as_path()));
                assert_eq!(&a2.bytes[..], &a1.bytes[..]);

                let b2 = run(second).expect("warm hit for second profile");
                assert_eq!(store.counts(), (hits0 + 2, misses0 + 2));
                assert_eq!(native_calls.load(Ordering::Relaxed), 2);
                assert_eq!(b2.cache_path.as_deref(), Some(b1_path.as_path()));
                assert_eq!(&b2.bytes[..], &b1.bytes[..]);
            }
        }
    }

    #[test]
    fn mark_generation_complete_marks_all_opened_profiles_and_skips_unopened() {
        let dir = TempDir::new("mark-complete");
        let h = host(1);
        let store = rooted(&dir, h);
        let container = cs();
        split(&store, &container, false, false, p(0x00), vesuvite_shader::translate_selected).expect("populate p00");
        split(&store, &container, false, false, p(0x03), vesuvite_shader::translate_selected).expect("populate p03");

        let done_path = |profile: SpirvProfile| {
            ProfileCacheStore::profile_dir(&dir.0, profile)
                .join(".journal")
                .join(format!("{}.done", &build_hash_hex_for(profile, &h)[..32]))
        };
        mark_generation_complete_under(ActiveConfig::Refused("test"), &store);
        assert!(!done_path(p(0x00)).exists(), "a refused session marks nothing");
        mark_generation_complete_under(ActiveConfig::Ok, &store);
        assert!(done_path(p(0x00)).is_file(), "p00 marked complete");
        assert!(done_path(p(0x03)).is_file(), "p03 marked complete");
        assert!(!ProfileCacheStore::profile_dir(&dir.0, p(0x01)).exists(), "p01 never opened");
        assert!(!ProfileCacheStore::profile_dir(&dir.0, p(0x02)).exists(), "p02 never opened");
    }

    #[test]
    fn aged_three_profile_collection_preserves_dormant_profile_entries() {
        let dir = TempDir::new("aged-3-profile-gc");
        let container = ps();
        let h = host(1);
        let (p00, p01, p02, p03) = (p(0x00), p(0x01), p(0x02), p(0x03));
        let run = |store: &ProfileCacheStore, profile, translate: Translator| {
            split(store, &container, false, false, profile, translate)
        };

        let store1 = rooted(&dir, h);
        let c0 = run(&store1, p00, vesuvite_shader::translate_selected).expect("populate p00");
        let c1 = run(&store1, p01, vesuvite_shader::translate_selected).expect("populate p01");
        let c2 = run(&store1, p02, vesuvite_shader::translate_selected).expect("populate p02");
        store1.mark_generation_complete();
        drop(store1);

        let p00_path = c0.cache_path.expect("p00 entry path");
        let p01_path = c1.cache_path.expect("p01 entry path");
        let p02_path = c2.cache_path.expect("p02 entry path");
        let p00_dir = ProfileCacheStore::profile_dir(&dir.0, p00);
        let p01_dir = ProfileCacheStore::profile_dir(&dir.0, p01);
        let p02_dir = ProfileCacheStore::profile_dir(&dir.0, p02);
        let age = std::time::Duration::from_secs(72 * 3600);

        set_file_age(&p00_path, age);
        let g0 = &build_hash_hex_for(p00, &h)[..32];
        set_file_age(&p00_dir.join(".journal").join(format!("{g0}.keys")), age);
        set_file_age(&p00_dir.join(".journal").join(format!("{g0}.done")), age);

        let plant_stale = |profile_dir: &Path, shard: &str, ch: char| -> PathBuf {
            let shard_dir = profile_dir.join(shard);
            std::fs::create_dir_all(&shard_dir).expect("create shard dir");
            let orphan = shard_dir.join(std::iter::repeat_n(ch, 62).collect::<String>());
            std::fs::write(&orphan, b"stale").expect("write stale entry");
            set_file_age(&orphan, age);
            let _ = std::fs::remove_file(profile_dir.join(".gc-stamp"));
            orphan
        };
        let p01_orphan = plant_stale(&p01_dir, "aa", '0');
        let p02_orphan = plant_stale(&p02_dir, "bb", '1');

        let store2 = rooted(&dir, h);
        let h1 = run(&store2, p01, test_support::refusing).expect("warm p01");
        let h2 = run(&store2, p02, test_support::refusing).expect("warm p02");
        assert_eq!(h1.cache_path.as_deref(), Some(p01_path.as_path()));
        assert_eq!(h2.cache_path.as_deref(), Some(p02_path.as_path()));
        store2.mark_generation_complete();

        // Wait for real vesuvite_pipeline::Cache GC threads on p01 and p02 to finish collecting.
        if !std::env::var_os("VSV_SHADER_CACHE_GC").is_some_and(|v| v == "0") {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            let stamp1 = p01_dir.join(".gc-stamp");
            let stamp2 = p02_dir.join(".gc-stamp");
            while (!stamp1.is_file() || !stamp2.is_file()) && std::time::Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            assert!(stamp1.is_file(), "real GC ran on p01");
            assert!(stamp2.is_file(), "real GC ran on p02");
            assert!(!p01_orphan.exists(), "p01 GC swept stale entry");
            assert!(!p02_orphan.exists(), "p02 GC swept stale entry");
        }

        assert!(p00_path.is_file(), "dormant aged p00 entry survived p01/p02 collection");
        assert!(p00_dir.join(".journal").join(format!("{g0}.keys")).is_file());
        assert!(p00_dir.join(".journal").join(format!("{g0}.done")).is_file());
        assert!(!ProfileCacheStore::profile_dir(&dir.0, p03).exists());

        let (hits_before, misses_before) = store2.counts();
        let h0 = run(&store2, p00, test_support::refusing).expect("warm p00 after p01/p02 GC");
        assert_eq!(store2.counts(), (hits_before + 1, misses_before));
        assert_eq!(h0.cache_path.as_deref(), Some(p00_path.as_path()));
        assert_eq!(&h0.bytes[..], &c0.bytes[..]);
    }

    #[test]
    fn single_decode_v2_cache_miss_decodes_once_and_matches_split_meta() {
        let h = host(1);
        let profile = SpirvProfile::default().under(ShaderInterface::Records { k_high: 0 });
        for (label, container) in [("single-decode-cs", cs()), ("single-decode-ps", ps())] {
            let dir_single = TempDir::new(label);
            let dir_ref = TempDir::new(&format!("{label}-ref"));
            let store_single = rooted(&dir_single, h);
            let store_ref = rooted(&dir_ref, h);

            let decode_calls = AtomicU64::new(0);
            let decode = |c: &[u8]| {
                decode_calls.fetch_add(1, Ordering::Relaxed);
                decode_v2_programs(c)
            };

            let single = store_single
                .spirv_shader_split_single_decode_with(
                    &container,
                    false,
                    false,
                    profile,
                    decode,
                    crate::pipeline::native_meta_from_programs,
                )
                .expect("single-decode cache miss succeeds");
            assert_eq!(decode_calls.load(Ordering::Relaxed), 1, "{label}: decoded exactly once on miss");
            assert_eq!(store_single.counts(), (0, 1));

            let hit = store_single
                .spirv_shader_split_single_decode_with(
                    &container,
                    false,
                    false,
                    profile,
                    decode,
                    crate::pipeline::native_meta_from_programs,
                )
                .expect("cache hit succeeds");
            assert_eq!(decode_calls.load(Ordering::Relaxed), 1, "{label}: zero decodes on cache hit");
            assert_eq!(store_single.counts(), (1, 1));
            assert_eq!(&hit.bytes[..], &single.bytes[..]);
            assert_eq!(hit.native, single.native);

            let reference = store_ref
                .spirv_shader_split(
                    &container,
                    false,
                    false,
                    profile,
                    crate::pipeline::native_meta_from_container,
                    vesuvite_shader::translate_selected,
                )
                .expect("reference split succeeds");
            assert_eq!(single.native, reference.native, "{label}: NativeMeta identical");
            assert_eq!(&single.bytes[..], &reference.bytes[..], "{label}: SPIR-V bytes identical");
            assert_eq!(single.identity, reference.identity, "{label}: CacheIdentity identical");
        }

        let dir_bad = TempDir::new("single-decode-bad");
        let store_bad = rooted(&dir_bad, h);
        let bad_calls = AtomicU64::new(0);
        let refusals_before = v2_refusals();
        let err = store_bad
            .spirv_shader_split_single_decode_with(
                b"not a dxbc container",
                false,
                false,
                profile,
                |c| {
                    bad_calls.fetch_add(1, Ordering::Relaxed);
                    decode_v2_programs(c)
                },
                crate::pipeline::native_meta_from_programs,
            )
            .err()
            .expect("invalid container refused");
        assert_eq!(bad_calls.load(Ordering::Relaxed), 1);
        assert!(v2_refusals() > refusals_before);
        assert!(!err.is_empty());
    }
}
