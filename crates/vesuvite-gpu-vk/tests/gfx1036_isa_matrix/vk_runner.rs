use std::collections::BTreeMap;
use std::sync::Mutex;

use super::{gpu, selector, types::*, vk_bindings};
use ash::vk;
use vesuvite_shader::{
    CompilerProvenance, emit,
    emit_spirv::{
        self as spv, SpirvOptions, SubgroupPinStages, TranslatedSpirv,
        types::{dec, op},
    },
};

fn failure(phase: FailurePhase, detail: impl std::fmt::Display) -> Failure {
    Failure {
        phase,
        target: None,
        case: None,
        detail: detail.to_string(),
        is_gpu_fault: false,
    }
}
fn preflight(detail: impl std::fmt::Display) -> Failure {
    failure(FailurePhase::Preflight, detail)
}

pub(super) const MAX_SET0_SSBO_RANGE: u64 = 0xFFFF_FFE0;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3SsboFacts {
    pub pipeline_robustness_supported: bool,
    pub has_robustness2_ext: bool,
    pub robust_buffer_access2_supported: bool,
    pub null_descriptor_supported: bool,
    pub robust_storage_buffer_access_size_alignment: vk::DeviceSize,
    pub robust_buffer_access_update_after_bind: bool,
}

pub(super) fn admit_d3_ssbo(f: &D3SsboFacts) -> Result<(), &'static str> {
    if !f.pipeline_robustness_supported {
        return Err("VK_EXT_pipeline_robustness unsupported");
    }
    if !f.has_robustness2_ext || !f.robust_buffer_access2_supported {
        return Err("robustBufferAccess2 unsupported");
    }
    if !f.null_descriptor_supported {
        return Err("nullDescriptor unsupported");
    }
    let align = f.robust_storage_buffer_access_size_alignment;
    if align == 0 || align > 4 {
        return Err("robustStorageBufferAccessSizeAlignment not in 1..=4");
    }
    if !f.robust_buffer_access_update_after_bind {
        return Err("robustBufferAccessUpdateAfterBind false");
    }
    Ok(())
}

pub(super) fn parse_robust_ssbo_loads_env(val: Option<&str>) -> bool {
    let Some(v) = val else {
        return true;
    };
    let t = v.trim();
    !(t == "0"
        || t.eq_ignore_ascii_case("false")
        || t.eq_ignore_ascii_case("off")
        || t.eq_ignore_ascii_case("no"))
}

pub(super) fn floor_set0_ssbo_range(range: u64) -> Option<u64> {
    let floored = range.min(MAX_SET0_SSBO_RANGE) & !3;
    (floored >= 4).then_some(floored)
}

pub(super) fn normalize_set0_ssbo_ranges(set0: &mut [gpu::Set0Binding]) {
    for binding in set0.iter_mut() {
        if binding.ty != vk::DescriptorType::STORAGE_BUFFER {
            continue;
        }
        for slot in &mut binding.slots {
            if let gpu::Set0Desc::Buffer { buf, offset, range } = *slot {
                *slot = match floor_set0_ssbo_range(range) {
                    Some(floored) => gpu::Set0Desc::Buffer {
                        buf,
                        offset,
                        range: floored,
                    },
                    None => gpu::Set0Desc::Null,
                };
            }
        }
    }
}

pub(super) fn ssbo_pipeline_robustness_info() -> vk::PipelineRobustnessCreateInfoEXT<'static> {
    vk::PipelineRobustnessCreateInfoEXT::default()
        .storage_buffers(vk::PipelineRobustnessBufferBehaviorEXT::ROBUST_BUFFER_ACCESS_2)
        .uniform_buffers(vk::PipelineRobustnessBufferBehaviorEXT::DEVICE_DEFAULT)
        .vertex_inputs(vk::PipelineRobustnessBufferBehaviorEXT::DEVICE_DEFAULT)
        .images(vk::PipelineRobustnessImageBehaviorEXT::DEVICE_DEFAULT)
}

fn has_set0_ssbo(plan: &ResourcePlan) -> bool {
    plan.table_bindings.iter().any(|binding| {
        let HeapTarget::Buffer(id) = binding.target else {
            return false;
        };
        plan.buffers
            .iter()
            .find(|b| b.id == id)
            .is_some_and(|b| !matches!(b.usage, BufferUsage::TypedReadOnly | BufferUsage::TypedReadWrite))
    })
}

#[derive(Debug, Clone)]
pub struct VkDeviceMeta {
    pub name: String,
    pub uuid: [u8; 16],
    pub pci_bdf: Option<String>,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_id: vk::DriverId,
    pub driver_version: u32,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub required_subgroup_size_stages: vk::ShaderStageFlags,
    pub d3_ssbo: D3SsboFacts,
}

impl VkDeviceMeta {
    pub fn d3_ssbo_admitted(&self) -> Result<(), &'static str> {
        admit_d3_ssbo(&self.d3_ssbo)
    }

    pub fn pinnable_stages(&self) -> SubgroupPinStages {
        use vesuvite_shader::HwStage as Stage;
        let mut stages = SubgroupPinStages::NONE;
        for (flag, stage) in [
            (vk::ShaderStageFlags::COMPUTE, Stage::Cs),
            (vk::ShaderStageFlags::VERTEX, Stage::Vs),
            (vk::ShaderStageFlags::FRAGMENT, Stage::Ps),
            (vk::ShaderStageFlags::MESH_EXT, Stage::Ms),
            (vk::ShaderStageFlags::GEOMETRY, Stage::Gs),
            (vk::ShaderStageFlags::TESSELLATION_CONTROL, Stage::Hs),
            (vk::ShaderStageFlags::TESSELLATION_EVALUATION, Stage::Es),
        ] {
            if self.required_subgroup_size_stages.contains(flag) {
                stages = stages.with(stage);
            }
        }
        stages
    }
}

struct Instance {
    _entry: ash::Entry,
    api: ash::Instance,
}
impl Drop for Instance {
    fn drop(&mut self) {
        unsafe { self.api.destroy_instance(None) }
    }
}
impl Instance {
    fn open() -> Result<Self, Failure> {
        let entry = unsafe { ash::Entry::load() }.map_err(preflight)?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let api = unsafe {
            entry.create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app),
                None,
            )
        }
        .map_err(preflight)?;
        Ok(Self { _entry: entry, api })
    }

    fn enumerate(&self) -> Result<Vec<(vk::PhysicalDevice, VkDeviceMeta)>, Failure> {
        let mut devices = Vec::new();
        for pd in unsafe { self.api.enumerate_physical_devices() }.map_err(preflight)? {
            let exts =
                unsafe { self.api.enumerate_device_extension_properties(pd) }.map_err(preflight)?;
            let has_ext = |target: &std::ffi::CStr| {
                exts.iter()
                    .any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == target))
            };
            let has_pci_bus_info = has_ext(vk::EXT_PCI_BUS_INFO_NAME);
            let has_robustness2 = has_ext(vk::EXT_ROBUSTNESS2_NAME);
            let has_pipeline_robustness = has_ext(vk::EXT_PIPELINE_ROBUSTNESS_NAME);
            let mut ids = vk::PhysicalDeviceIDProperties::default();
            let mut driver = vk::PhysicalDeviceDriverProperties::default();
            let mut subgroup = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
            let mut pci = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
            let mut desc_idx = vk::PhysicalDeviceDescriptorIndexingProperties::default();
            let mut robust2_props = vk::PhysicalDeviceRobustness2PropertiesEXT::default();
            let mut props = vk::PhysicalDeviceProperties2::default()
                .push_next(&mut ids)
                .push_next(&mut driver)
                .push_next(&mut subgroup)
                .push_next(&mut desc_idx);
            if has_pci_bus_info {
                props = props.push_next(&mut pci);
            }
            if has_robustness2 {
                props = props.push_next(&mut robust2_props);
            }
            unsafe { self.api.get_physical_device_properties2(pd, &mut props) };
            let p = props.properties;
            let mut robust2_feats = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
            let mut pipe_robust_feats = vk::PhysicalDevicePipelineRobustnessFeaturesEXT::default();
            if has_robustness2 || has_pipeline_robustness {
                let mut f2 = vk::PhysicalDeviceFeatures2::default();
                if has_robustness2 {
                    f2 = f2.push_next(&mut robust2_feats);
                }
                if has_pipeline_robustness {
                    f2 = f2.push_next(&mut pipe_robust_feats);
                }
                unsafe { self.api.get_physical_device_features2(pd, &mut f2) };
            }
            let d3_ssbo = D3SsboFacts {
                pipeline_robustness_supported: has_pipeline_robustness
                    && pipe_robust_feats.pipeline_robustness == vk::TRUE,
                has_robustness2_ext: has_robustness2,
                robust_buffer_access2_supported: has_robustness2
                    && robust2_feats.robust_buffer_access2 == vk::TRUE,
                null_descriptor_supported: has_robustness2
                    && robust2_feats.null_descriptor == vk::TRUE,
                robust_storage_buffer_access_size_alignment: if has_robustness2 {
                    robust2_props.robust_storage_buffer_access_size_alignment
                } else {
                    0
                },
                robust_buffer_access_update_after_bind: desc_idx
                    .robust_buffer_access_update_after_bind
                    == vk::TRUE,
            };
            if p.api_version < vk::API_VERSION_1_3
                || !matches!(
                    p.device_type,
                    vk::PhysicalDeviceType::DISCRETE_GPU | vk::PhysicalDeviceType::INTEGRATED_GPU
                )
            {
                continue;
            }
            let name = p
                .device_name_as_c_str()
                .map_err(preflight)?
                .to_string_lossy()
                .into_owned();
            if ["llvmpipe", "lavapipe", "swiftshader"]
                .iter()
                .any(|s| name.to_lowercase().contains(s))
            {
                continue;
            }
            let pci_bdf = has_pci_bus_info.then(|| {
                format!(
                    "{:04x}:{:02x}:{:02x}.{:x}",
                    pci.pci_domain, pci.pci_bus, pci.pci_device, pci.pci_function
                )
            });
            devices.push((
                pd,
                VkDeviceMeta {
                    name,
                    uuid: ids.device_uuid,
                    pci_bdf,
                    vendor_id: p.vendor_id,
                    device_id: p.device_id,
                    driver_id: driver.driver_id,
                    driver_version: p.driver_version,
                    min_subgroup_size: subgroup.min_subgroup_size,
                    max_subgroup_size: subgroup.max_subgroup_size,
                    required_subgroup_size_stages: subgroup.required_subgroup_size_stages,
                    d3_ssbo,
                },
            ));
        }
        Ok(devices)
    }
}

pub struct VkComputeRunner {
    target: Target,
    pub gpu: &'static Mutex<gpu::Gpu>,
    pub meta: VkDeviceMeta,
    caps: gpu::SpirvExtCaps,
    atomic: Option<R64AtomicDevice>,
    d3: Option<D3SsboDevice>,
    d3_enabled: bool,
}

pub struct VkComputeSet {
    pub radv64: VkComputeRunner,
    pub radv32: VkComputeRunner,
    pub rtx4090_32: VkComputeRunner,
    pub fp_env_report: FpEnvReport,
}

impl VkComputeSet {
    pub fn flush_pipeline_cache(&mut self) {
        self.radv64.flush_pipeline_cache();
        self.radv32.flush_pipeline_cache();
        self.rtx4090_32.flush_pipeline_cache();
    }
}

impl Drop for VkComputeSet {
    fn drop(&mut self) {
        self.flush_pipeline_cache();
    }
}

fn pin(target: Target) -> u32 {
    match target {
        Target::Radv64 => 64,
        Target::Radv32 | Target::Rtx4090_32 => 32,
        Target::RawGfx1036 => unreachable!(),
    }
}

pub fn open_all() -> Result<VkComputeSet, Failure> {
    let instance = Instance::open()?;
    let devices = instance.enumerate()?;
    let host = std::panic::catch_unwind(gpu::host)
        .map_err(|_| preflight("Vulkan host initialization failed"))?;
    let select = |target| -> Result<VkComputeRunner, Failure> {
        let expected = if target == Target::Rtx4090_32 {
            (gpu::VENDOR_NVIDIA, 0x2684, vk::DriverId::NVIDIA_PROPRIETARY)
        } else {
            (gpu::VENDOR_AMD, 0x164e, vk::DriverId::MESA_RADV)
        };
        let matches: Vec<_> = devices
            .iter()
            .filter(|(_, m)| (m.vendor_id, m.device_id, m.driver_id) == expected)
            .collect();
        let [(_, meta)] = matches.as_slice() else {
            return Err(preflight(format!(
                "{target:?} expected one hardware device, found {}",
                matches.len()
            )));
        };
        if meta.uuid == [0; 16]
            || devices.iter().filter(|(_, m)| m.uuid == meta.uuid).count() != 1
            || !meta
                .required_subgroup_size_stages
                .contains(vk::ShaderStageFlags::COMPUTE)
            || !(meta.min_subgroup_size..=meta.max_subgroup_size).contains(&pin(target))
        {
            return Err(preflight(format!(
                "ambiguous UUID or unsupported compute pin {target:?}: {meta:?}"
            )));
        }
        let mut found = None;
        for m in &host.gpus {
            let g = m.lock().map_err(|_| preflight("GPU mutex poisoned"))?;
            if g.device_uuid() != meta.uuid {
                continue;
            }
            if g.info.vendor != meta.vendor_id
                || g.info.required_subgroup_size_stages != meta.required_subgroup_size_stages
                || (g.info.min_subgroup_size, g.info.max_subgroup_size)
                    != (meta.min_subgroup_size, meta.max_subgroup_size)
                || found.replace((m, g.spirv_caps())).is_some()
            {
                return Err(preflight(format!(
                    "ambiguous or inconsistent Vulkan host identity {meta:?}"
                )));
            }
        }
        let (gpu, caps) = found.ok_or_else(|| {
            preflight(format!(
                "missing Vulkan host device {meta:?}, skipped {:?}",
                host.skipped
            ))
        })?;
        let d3_enabled = parse_robust_ssbo_loads_env(
                std::env::var("VSV_VK_ROBUST_SSBO_LOADS").ok().as_deref(),
            )
            && meta.d3_ssbo_admitted().is_ok();
        Ok(VkComputeRunner {
            gpu,
            target,
            meta: meta.clone(),
            caps,
            atomic: None,
            d3: None,
            d3_enabled,
        })
    };
    Ok(VkComputeSet {
        radv64: select(Target::Radv64)?,
        radv32: select(Target::Radv32)?,
        rtx4090_32: select(Target::Rtx4090_32)?,
        fp_env_report: Default::default(),
    })
}

static EMIT: Mutex<()> = Mutex::new(());

pub fn with_emit_settings<T>(
    wave: u32,
    f: impl FnOnce() -> Result<T, Failure>,
) -> Result<T, Failure> {
    if !matches!(wave, 32 | 64) {
        return Err(failure(FailurePhase::Translate, "invalid host wave"));
    }
    let _lock = EMIT
        .lock()
        .map_err(|_| failure(FailurePhase::Translate, "emitter mutex poisoned"))?;
    f()
}

fn translate(
    case: &Case,
    wave: u32,
    stages: SubgroupPinStages,
    caps: gpu::SpirvExtCaps,
    float_contract: vesuvite_shader::FloatContract,
    robust_ssbo_loads: bool,
) -> Result<(CompilerProvenance, TranslatedSpirv), Failure> {
    let opts = SpirvOptions {
        float_contract,
        pinnable_subgroup_stages: Some(stages),
        pin32_stages: Some(if wave == 32 { stages } else { SubgroupPinStages(0) }),
        pin64_stages: Some(if wave == 64 { stages } else { SubgroupPinStages(0) }),
        heap_image_dims: true,
        robust_ssbo_loads,
        ..caps.options()
    };
    let selected = with_emit_settings(wave, || {
        selector::translate(&case.container, opts, wave)
            .map_err(|e| failure(FailurePhase::Translate, e))
    })?;
    if robust_ssbo_loads {
        let attested = selected
            .translation_identity
            .as_ref()
            .is_some_and(|id| id.options.robust_ssbo_loads);
        if !attested {
            return Err(failure(
                FailurePhase::Translate,
                "requested robust_ssbo_loads=true but translation identity did not attest it",
            ));
        }
    }
    let (compiler, t) = (selected.compiler, selected.translated);
    vesuvite_shader::spirv_val::validate(t.shader.spirv_bytes(), "vulkan1.3")
        .map_err(|e| failure(FailurePhase::SpirvVal, e))?;
    if t.substitution != spv::Substitution::None {
        return Err(failure(
            FailurePhase::Translate,
            format!("substitution {:?}", t.substitution),
        ));
    }
    if t.shader.required_subgroup_size.is_some_and(|n| n != wave)
        || t.shader.workgroup_size != Some(physical_threads(case.launch.threads, &t.form))
    {
        return Err(failure(
            FailurePhase::Translate,
            format!(
                "wave {wave}, threads {:?} conflict with shader {:?} {:?}",
                case.launch.threads, t.shader.required_subgroup_size, t.shader.workgroup_size
            ),
        ));
    }
    Ok((compiler, t))
}

/// The `LocalSize` a form declares for a guest workgroup: lane pairs run two guest lanes per flattened invocation.
fn physical_threads(threads: [u32; 3], form: &spv::SpirvForm) -> [u32; 3] {
    if form.lane_pairs {
        [threads.iter().product::<u32>() / 2, 1, 1]
    } else {
        threads
    }
}

fn submission_error(detail: String) -> Failure {
    let wait = detail.starts_with("wait:");
    Failure {
        is_gpu_fault: wait || detail.contains("ERROR_DEVICE_LOST") || detail.contains("poisoned"),
        ..failure(
            if wait {
                FailurePhase::Wait
            } else {
                FailurePhase::Submit
            },
            detail,
        )
    }
}

impl VkComputeRunner {
    pub fn flush_pipeline_cache(&mut self) {
        if let Some(R64AtomicDevice::Ready(state)) = self.atomic.as_mut()
            && !state.poisoned
        {
            state.pipeline_cache.flush(&state.device);
        }
        if let Some(D3SsboDevice::Ready(state)) = self.d3.as_mut()
            && !state.poisoned
        {
            state.pipeline_cache.flush(&state.device);
        }
        if let Ok(mut g) = self.gpu.lock() {
            g.flush_pipeline_cache();
        }
    }

    pub fn d3_ssbo_enabled(&self) -> bool {
        self.d3_enabled
    }

    pub fn set_d3_ssbo_enabled(&mut self, enabled: bool) {
        self.d3_enabled = enabled;
    }

    pub fn run_d3_attested(&mut self, case: &Case) -> Result<(Readback, usize), Failure> {
        self.meta
            .d3_ssbo_admitted()
            .map_err(|reason| preflight(format!("D3 SSBO unsupported on {}: {reason}", self.meta.name)))?;
        let mut array_len_ops = 0usize;
        let rb = self
            .dispatch(case, true, |words| {
                array_len_ops = vk_bindings::instructions(words)
                    .filter(|&(code, _)| code == op::ARRAY_LENGTH)
                    .count();
            })
            .map_err(|mut e| {
                e.target = Some(self.target);
                e.case = Some(case.id);
                e
            })?;
        Ok((rb, array_len_ops))
    }

    fn float_contract(&self) -> vesuvite_shader::FloatContract {
        selector::run_float_contract(self.meta.vendor_id, pin(self.target))
    }

    /// The comparator policy for this runner's readbacks: the contract every `dispatch` translates under, on this device's vendor.
    pub fn float_compare(&self) -> selector::FloatCompare {
        selector::FloatCompare::for_run(self.meta.vendor_id, self.float_contract())
    }

    fn dispatch(
        &mut self,
        case: &Case,
        force_d3: bool,
        inspect: impl FnOnce(&[u32]),
    ) -> Result<Readback, Failure> {
        let wave = pin(self.target);
        let float = self.float_contract();
        let mut caps = self.caps;
        let is_r64 = matches!(
            case.resources.images.as_slice(),
            [im] if im.format == ImageFormat::R64Uint
        );
        let use_d3 = !is_r64
            && case.resources.images.is_empty()
            && case.resources.samplers.is_empty()
            && (force_d3
                || (self.d3_enabled && has_set0_ssbo(&case.resources)));
        let atomic = if let [im] = case.resources.images.as_slice()
            && im.format == ImageFormat::R64Uint
        {
            if self.atomic.is_none() {
                let mut gpu = self
                    .gpu
                    .lock()
                    .map_err(|_| submission_error("GPU mutex poisoned".into()))?;
                gpu.usable().map_err(submission_error)?;
                self.atomic = Some(R64AtomicDevice::open(&self.meta)?);
            }
            let device = self.atomic.as_mut().unwrap();
            match device {
                R64AtomicDevice::Ready(state) => caps = gpu::SpirvExtCaps::common([caps, state.caps]),
                R64AtomicDevice::Poisoned(reason) => {
                    return Err(submission_error(format!("R64 device poisoned: {reason}")));
                }
            }
            Some((device, im))
        } else {
            None
        };
        let d3_dev = if use_d3 {
            if self.d3.is_none() {
                let mut gpu = self
                    .gpu
                    .lock()
                    .map_err(|_| submission_error("GPU mutex poisoned".into()))?;
                gpu.usable().map_err(submission_error)?;
                self.d3 = Some(D3SsboDevice::open(&self.meta)?);
            }
            let device = self.d3.as_mut().unwrap();
            match device {
                D3SsboDevice::Ready(state) => {
                    assert!(
                        !state.device_wide_robust_buffer_access
                            && !state.device_wide_robust_buffer_access2
                            && state.pipeline_robustness_ssbo2,
                        "D3 device must run with device-wide RBA/RBA2 OFF and per-pipeline SSBO RBA2 ON"
                    );
                    caps = gpu::SpirvExtCaps::common([caps, state.caps]);
                }
                D3SsboDevice::Poisoned(reason) => {
                    return Err(submission_error(format!("D3 device poisoned: {reason}")));
                }
            }
            Some(device)
        } else {
            None
        };
        let (compiler, t) = translate(case, wave, self.meta.pinnable_stages(), caps, float, use_d3)?;
        inspect(&t.shader.spirv);
        let mut job = vk_bindings::build_job(case, &t)?;
        normalize_set0_ssbo_ranges(&mut job.set0);
        job.required_subgroup_size = Some(wave);
        let mut gpu = self
            .gpu
            .lock()
            .map_err(|_| submission_error("GPU mutex poisoned".into()))?;
        let plan = gpu.subgroup_plan(job.spirv, Some(wave));
        if plan.required_subgroup_size != Some(wave) {
            return Err(preflight(format!("cannot pin compute wave {wave}")));
        }
        let raw = if let Some((device, im)) = atomic {
            gpu.usable().map_err(submission_error)?;
            device.run(&job, im, plan.require_full_subgroups)?
        } else if let Some(device) = d3_dev {
            gpu.usable().map_err(submission_error)?;
            device.run(&job, plan.require_full_subgroups)?
        } else {
            gpu.run_corpus(&job).map_err(submission_error)?
        };
        let mut out = vk_bindings::readback(&case.resources, raw)?;
        out.compiler = Some(compiler);
        out.stage_pins.insert(
            HwStage::Cs,
            StagePinStatus {
                requested: Some(wave),
                supported: true,
                applied: plan.required_subgroup_size,
                note: if use_d3 {
                    "required subgroup size (D3 pipeline_robustness ssbo2)".into()
                } else {
                    "required subgroup size".into()
                },
            },
        );
        Ok(out)
    }

    fn run_inspected(
        &mut self,
        case: &Case,
        inspect: impl FnOnce(&[u32]),
    ) -> Result<Readback, Failure> {
        self.dispatch(case, false, inspect).map_err(|mut e| {
            e.target = Some(self.target);
            e.case = Some(case.id);
            e
        })
    }
}
impl ComputeRunner for VkComputeRunner {
    fn target(&self) -> Target {
        self.target
    }
    fn run(&mut self, case: &Case) -> Result<Readback, Failure> {
        self.run_inspected(case, |_| {})
    }
}
#[derive(Debug, Clone, Default)]
pub struct FpEnvReport {
    pub bits: BTreeMap<Target, BTreeMap<String, Vec<u64>>>,
    pub spirv: BTreeMap<Target, FloatControls>,
    pub per_target_status: BTreeMap<Target, Result<(), String>>,
    pub faulted_targets: BTreeMap<Target, String>,
    pub passed: bool,
}

impl FpEnvReport {
    pub fn target_error(&self, target: Target) -> Option<String> {
        match self.per_target_status.get(&target) {
            Some(Ok(())) => None,
            Some(Err(reason)) => Some(reason.clone()),
            None => Some(format!("FP environment not probed for {target:?}")),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct FloatControls {
    pub execution_modes: Vec<Vec<u32>>,
    pub capabilities: Vec<u32>,
    pub decorations: Vec<Vec<u32>>,
}

fn inspect_controls(words: &[u32]) -> FloatControls {
    let mut report = FloatControls::default();
    for (code, args) in vk_bindings::instructions(words) {
        match code {
            op::EXECUTION_MODE if matches!(args[1], 4459..=4463 | 6028) => {
                report.execution_modes.push(args[1..].to_vec())
            }
            op::CAPABILITY => report.capabilities.push(args[0]),
            op::DECORATE if matches!(args[1], 0 | 39 | 40 | dec::NO_CONTRACTION) => {
                report.decorations.push(args.to_vec())
            }
            op::MEMBER_DECORATE if matches!(args[2], 0 | 39 | 40 | dec::NO_CONTRACTION) => {
                report.decorations.push(args.to_vec())
            }
            _ => {}
        }
    }
    report
}

const FP_TAG: u32 = 0x4650_0001;
const PROBE_FMA_SLOT: u8 = 12;
const PROBE_MUL_ADD_SLOT: u8 = 13;
const PROBE_MUL_ADD_CONTRACTED_BITS: u32 = 0x337f_fffe;
const PROBES: [(&str, u8, ValueKind); 14] = [
    ("f32_subnormal_add", 0, ValueKind::Float32),
    ("f32_normal_to_subnormal_mul", 1, ValueKind::Float32),
    ("f64_subnormal_add", 2, ValueKind::Float64),
    ("f64_normal_to_subnormal_mul", 4, ValueKind::Float64),
    ("f16_cvt_from_f32", 6, ValueKind::Float16Lo),
    ("f16_subnormal_add", 7, ValueKind::Float16Lo),
    ("f32_halfway_even", 8, ValueKind::Float32),
    ("f32_halfway_odd", 9, ValueKind::Float32),
    ("signed_zero", 10, ValueKind::Float32),
    ("clamp_nan", 11, ValueKind::Float32),
    ("fma", PROBE_FMA_SLOT, ValueKind::Float32),
    ("mul_add", PROBE_MUL_ADD_SLOT, ValueKind::Float32),
    ("f16_cvt_to_f32", 14, ValueKind::Float32),
    ("f16_normal_to_subnormal_mul", 15, ValueKind::Float16Lo),
];

fn fp_case() -> Result<Case, Failure> {
    use super::asm::{self, op, v};
    use super::inputs::*;
    use super::kernel_gen::{KernelBuilder, build_input_load_v};
    let mut b = KernelBuilder::new(Wave::W64, true, FP_TAG);
    b.set_float_env(RAW_FLOAT_MODE, RAW_DX10_CLAMP, RAW_IEEE_MODE)
        .emit_prologue();
    let inputs = [
        F32_POS_SUBNORMAL_MAX,
        F32_POS_NORMAL_MIN,
        F64_POS_SUBNORMAL_MAX as u32,
        (F64_POS_SUBNORMAL_MAX >> 32) as u32,
        0,
        (F64_POS_NORMAL_MIN >> 32) as u32,
        0,
        0x3fe0_0000,
        0x3380_0000,
        u32::from(F16_POS_SUBNORMAL_MAX),
        0x3380_0000,
        F32_ONE,
        F32_NEG_ZERO,
        F32_POS_QNAN_PAYLOAD2,
        F32_ABOVE_ONE,
        F32_BELOW_ONE,
        F32_NEG_ONE,
        u32::from(F16_POS_NORMAL_MIN),
        0x3800,
        0x3f00_0000,
    ];
    for (i, x) in inputs.into_iter().enumerate() {
        let col = b.add_input_column([x; MAX_LANES]);
        build_input_load_v(&mut b, 8 + i as u8, col);
    }
    for dst in [38, 39, 47] {
        b.v_mov_lit(dst, 0);
    }
    let first = asm::vop2(op::V_ADD_F32, 32, v(8), 8);
    b.mark_target_pc();
    b.emit_word(first)
        .vop2(op::V_MUL_F32, 33, v(9), 27)
        .vop3(0x164, 34, v(10), v(10), 0)
        .vop3(0x165, 36, v(12), v(14), 0)
        .vop1(op::V_CVT_F16_F32, 38, v(16))
        .vop2(op::V_ADD_F16, 39, v(17), 17)
        .vop2(op::V_ADD_F32, 40, v(19), 18)
        .vop2(op::V_ADD_F32, 41, v(22), 18)
        .vop2(op::V_MUL_F32, 42, v(20), 19)
        .vop3_mod(op::V3_ADD_F32, 43, v(21), v(19), 0, 0, 0, 0, 0, true)
        .vop3(op::V3_FMA_F32, 44, v(22), v(23), v(24))
        .vop2(op::V_MUL_F32, 45, v(22), 23)
        .vop2(op::V_ADD_F32, 45, v(45), 24)
        .vop1(op::V_CVT_F32_F16, 46, v(17))
        .vop2(op::V_MUL_F16, 47, v(25), 26);
    b.emit_store_vgprs(&std::array::from_fn::<_, 16, _>(|i| 32 + i as u8))
        .emit_store_completion()
        .emit_epilogue()
        .observe_standard_frame();
    for (name, slot, kind) in PROBES {
        b.observe_vgpr(slot, name, kind, PrecisionRule::ExactBits);
    }
    let witness = Witness {
        key: CellKey {
            encoding: CensusEncoding::Vop2,
            name: "v_add_f32".into(),
            modifiers: vec![],
        },
        opcode: op::V_ADD_F32 as u16,
        words: vec![first],
        stage: HwStage::Cs,
        wave: Wave::W64,
        hash: 0,
        offset: 0,
    };
    b.finalize(
        CaseId {
            cell: CellId(u16::MAX),
            guest: Wave::W64,
            variant: VariantId::Baseline,
        },
        &witness,
        "fp_environment",
    )
}

fn probe_bits(data: &Readback, target: Target) -> Result<BTreeMap<String, Vec<u64>>, Failure> {
    use super::capture::{TOTAL_LANES, lane_record_offset, vgpr_slot_offset};
    let err = |s: &str| Failure {
        target: Some(target),
        ..failure(FailurePhase::FpEnv, s)
    };
    let bytes = data
        .regions
        .get(&RegionName::Output)
        .ok_or_else(|| err("missing probe output"))?;
    let mut bits = BTreeMap::<String, Vec<u64>>::new();
    for lane in 0..TOTAL_LANES {
        let word = |off| -> Result<u32, Failure> {
            let start = lane_record_offset(lane, off) as usize;
            let b = bytes
                .get(start..start + 4)
                .ok_or_else(|| err("short FP probe output"))?;
            Ok(u32::from_le_bytes(b.try_into().unwrap()))
        };
        if word(CASE_TAG_OFFSET)? != FP_TAG
            || word(LOCAL_ID_OFFSET)? != u32::from(lane)
            || word(COMPLETION_OFFSET)? != COMPLETION_SENTINEL
            || word(POISON_OFFSET)? != POISON_SENTINEL
        {
            return Err(err(&format!("incomplete probe lane {lane}")));
        }
        for (name, slot, kind) in PROBES {
            let start = vgpr_slot_offset(slot);
            let lo = word(start)?;
            if lo == POISON_SENTINEL {
                return Err(err(&format!("missing {name} lane {lane}")));
            }
            let value = match kind {
                ValueKind::Float64 => u64::from(lo) | u64::from(word(start + 4)?) << 32,
                ValueKind::Float16Lo => u64::from(lo & 0xffff),
                _ => u64::from(lo),
            };
            bits.entry(name.to_owned()).or_default().push(value);
        }
    }
    Ok(bits)
}

fn read_fp_probe_u32(data: &Readback, lane: u16, slot: u8) -> Option<u32> {
    use super::capture::{lane_record_offset, vgpr_slot_offset};
    let start = lane_record_offset(lane, vgpr_slot_offset(slot)) as usize;
    let bytes = data
        .regions
        .get(&RegionName::Output)?
        .get(start..start.checked_add(4)?)?;
    Some(u32::from_le_bytes(bytes.try_into().unwrap()))
}

// Under NvObservation, omitting exec_modes lets NVVM contract mul_add's V_MUL_F32+V_ADD_F32 into FFMA matching the fma probe.
fn is_nv_contracted_mul_add(reference: &Readback, m: &super::compare::MismatchRecord) -> bool {
    if m.field != "mul_add" || m.component != 0 || m.rule != PrecisionRule::ExactBits {
        return false;
    }
    let Some(ref_fma) = read_fp_probe_u32(reference, m.lane, PROBE_FMA_SLOT) else {
        return false;
    };
    ref_fma == PROBE_MUL_ADD_CONTRACTED_BITS
        && m.ref_bits == Some(u64::from(super::inputs::F32_POS_ZERO))
        && m.actual_bits == Some(u64::from(ref_fma))
}

fn compare_fp_environment(
    policy: selector::FloatCompare,
    case: &Case,
    reference: &Readback,
    denorm_preserved: Option<&Readback>,
    actual: &Readback,
) -> super::compare::CompareResult {
    let mut comparison =
        super::compare::compare_readbacks_with(policy, case, reference, denorm_preserved, actual);
    if policy == selector::FloatCompare::NvObservation {
        let before = comparison.mismatches.len();
        comparison
            .mismatches
            .retain(|m| !is_nv_contracted_mul_add(reference, m));
        comparison.nv_observation_accepts += before - comparison.mismatches.len();
    }
    comparison
}

pub fn run_fp_environment_probes(
    raw: &mut super::pm4_runner::RawGfx1036Runner,
    vk: &mut VkComputeSet,
) -> Result<FpEnvReport, Failure> {
    vk.fp_env_report = FpEnvReport::default();
    let report = &mut vk.fp_env_report;
    let case = fp_case()?;
    let reference = match raw.run(&case) {
        Ok(rb) => rb,
        Err(e) => {
            report
                .per_target_status
                .insert(raw.target(), Err(e.to_string()));
            if e.is_gpu_fault {
                report
                    .faulted_targets
                    .insert(raw.target(), e.detail.clone());
            }
            return Err(e);
        }
    };
    let raw_frame = super::compare::verify_capture_frame(&case, &reference);
    if let Some(first) = raw_frame.first() {
        let err = Failure {
            target: Some(raw.target()),
            ..failure(
                FailurePhase::FpEnv,
                format!("raw FP probe capture frame invalid: {first:?}"),
            )
        };
        report
            .per_target_status
            .insert(raw.target(), Err(err.to_string()));
        return Err(err);
    }
    match probe_bits(&reference, raw.target()) {
        Ok(bits) => {
            report.bits.insert(raw.target(), bits);
            report.per_target_status.insert(raw.target(), Ok(()));
        }
        Err(e) => {
            report
                .per_target_status
                .insert(raw.target(), Err(e.to_string()));
            return Err(e);
        }
    }
    let relaxed = [&vk.radv64, &vk.radv32, &vk.rtx4090_32].iter().any(|r| r.float_compare() == selector::FloatCompare::NvObservation);
    let denorm_preserved = match relaxed.then(|| raw.run(&super::compare::denorm_preserved_case(&case))) {
        Some(Err(e)) => {
            report.per_target_status.insert(raw.target(), Err(format!("denorm-preserving raw probe: {e}")));
            return Err(e);
        }
        Some(Ok(rb)) => Some(rb),
        None => None,
    };
    let mut first_error: Option<Failure> = None;
    for runner in [&mut vk.radv64, &mut vk.radv32, &mut vk.rtx4090_32] {
        let target = runner.target();
        let actual = match runner.run_inspected(&case, |words| {
            report.spirv.insert(target, inspect_controls(words));
        }) {
            Ok(rb) => rb,
            Err(e) => {
                report.per_target_status.insert(target, Err(e.to_string()));
                if e.is_gpu_fault {
                    report.faulted_targets.insert(target, e.detail.clone());
                }
                if first_error
                    .as_ref()
                    .is_none_or(|prev| e.is_gpu_fault && !prev.is_gpu_fault)
                {
                    first_error = Some(e);
                }
                continue;
            }
        };
        match probe_bits(&actual, target) {
            Ok(bits) => {
                report.bits.insert(target, bits);
            }
            Err(e) => {
                report.per_target_status.insert(target, Err(e.to_string()));
                first_error.get_or_insert(e);
                continue;
            }
        }
        let comparison = compare_fp_environment(
            runner.float_compare(),
            &case,
            &reference,
            denorm_preserved.as_ref(),
            &actual,
        );
        if let Some(first) = comparison.mismatches.first() {
            let detail = format!(
                "FP probe mismatch ({} total, first: {first:?})",
                comparison.mismatches.len()
            );
            report.per_target_status.insert(target, Err(detail.clone()));
            first_error.get_or_insert(Failure {
                target: Some(target),
                ..failure(FailurePhase::FpEnv, detail)
            });
        } else {
            report.per_target_status.insert(target, Ok(()));
        }
    }
    if let Some(e) = first_error {
        return Err(e);
    }
    report.passed = true;
    Ok(report.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frozen_table_is_one_word_and_live_bindings_exclude_null_slots() {
        use crate::buffer::tests::synthetic_witness;
        use vesuvite_shader::gfx10::Encoding;
        let frozen = frozen_vectors();
        for (key, encoding, words) in [
            (&frozen.memory.key, Encoding::Mubuf, frozen.memory.tested),
            (&frozen.sampler.key, Encoding::Mimg, frozen.sampler.tested),
        ] {
            let entry = crate::manifest::manifest().by_key(key).unwrap();
            let id = CaseId {
                cell: entry.id,
                guest: Wave::W64,
                variant: VariantId::Directed,
            };
            let witness = synthetic_witness(entry, encoding, |_| words.to_vec());
            let mut case = if key.encoding == CensusEncoding::Mubuf {
                crate::buffer::emit_buffer_case(id, &witness).unwrap()
            } else {
                crate::mimg::emit_mimg_case(id, &witness).unwrap()
            };
            let (_, t) = translate(&case, 64, SubgroupPinStages::RADV_DEFAULT, Default::default(), vesuvite_shader::FloatContract::Exact, false).unwrap();
            let table = t
                .shader
                .user_data
                .iter()
                .find(|u| u.root == vesuvite_shader::RootType::Table)
                .unwrap();
            let job = vk_bindings::build_job(&case, &t).unwrap();
            let word = table.index as usize * 4;
            let at = spv::PC_OFF_CS_UD as usize + word;
            assert_eq!(job.push[at..at + 4], VK_TABLE_USER_WORD.to_le_bytes());
            assert!(
                job.push_ptrs
                    .iter()
                    .all(|(offset, _, _)| *offset + 8 <= at || *offset >= at + 4)
            );
            let user = job
                .ptrs
                .iter()
                .find(|p| p.buf == 1 && p.at == spv::ROOT_OFF_USER_DATA as usize)
                .unwrap()
                .target;
            assert_eq!(
                job.buffers[user][word..word + 4],
                VK_TABLE_USER_WORD.to_le_bytes()
            );
            assert!(
                job.ptrs
                    .iter()
                    .all(|p| p.buf != user || p.at + 8 <= word || p.at >= word + 4)
            );
            assert_eq!(job.set0.len(), 1);
            let slots = &job.set0[0].slots;
            assert_ne!(slots[LIVE_HEAP_SLOT as usize], gpu::Set0Desc::Null);
            for null in [TITLE_NULL_SLOT, HEAP_NULL_SLOT] {
                assert_eq!(slots[null as usize], gpu::Set0Desc::Null);
            }
            if let Some(im) = case.resources.images.first_mut() {
                assert_eq!(job.samplers[0].min, vk::Filter::LINEAR);
                im.format = ImageFormat::R32Uint;
                assert!(vk_bindings::build_job(&case, &t).is_err());
            }
        }
    }

    #[test]
    fn fp_probes_generate_live_inputs_and_exact_observations() {
        let case = fp_case().unwrap();
        assert_eq!(
            (
                case.launch.float_mode,
                case.launch.ieee_mode,
                case.launch.dx10_clamp
            ),
            (0xc0, false, true)
        );
        for (name, _, _) in PROBES {
            assert_eq!(
                case.observations
                    .iter()
                    .filter(|o| o.id == name && o.precision == PrecisionRule::ExactBits)
                    .count(),
                64
            );
        }
        // Both live targets expose maximal reconvergence, which v2 needs to pair a Wave64 guest on a 32-wide host.
        let caps = gpu::SpirvExtCaps { maximal_reconvergence: true, ..Default::default() };
        for wave in [32, 64] {
            let (_, t) = translate(&case, wave, SubgroupPinStages::RADV_DEFAULT, caps, vesuvite_shader::FloatContract::Exact, false).unwrap();
            let job = vk_bindings::build_job(&case, &t).unwrap();
            assert_eq!(job.groups, [1; 3]);
            assert!(
                inspect_controls(&t.shader.spirv)
                    .capabilities
                    .contains(&spv::types::cap::FLOAT64)
            );
        }
    }

    #[test]
    fn lane_pairs_declare_half_the_flattened_guest_workgroup() {
        let plain = spv::SpirvForm {
            base: spv::FormBase::Plain,
            local: spv::LocalWaves::Off,
            lane_pairs: false,
            wave_wide: false,
            console_branches: false,
            stall_guard_off: false,
        };
        let pairs = spv::SpirvForm { lane_pairs: true, ..plain };
        assert_eq!(physical_threads([64, 1, 1], &plain), [64, 1, 1]);
        assert_eq!(physical_threads([8, 8, 1], &plain), [8, 8, 1]);
        assert_eq!(physical_threads([64, 1, 1], &pairs), [32, 1, 1]);
        assert_eq!(physical_threads([8, 8, 2], &pairs), [64, 1, 1]);
    }

    #[test]
    fn fp_env_report_target_error_flags_unprobed_and_failed_targets() {
        let mut report = FpEnvReport::default();
        assert!(report.target_error(Target::Radv64).is_some());
        report.per_target_status.insert(Target::Radv64, Ok(()));
        report
            .per_target_status
            .insert(Target::Rtx4090_32, Err("subnormal mismatch".into()));
        assert_eq!(report.target_error(Target::Radv64), None);
        assert!(report.target_error(Target::Radv32).is_some());
        assert_eq!(
            report.target_error(Target::Rtx4090_32).as_deref(),
            Some("subnormal mismatch")
        );
    }

    #[test]
    fn set0_ssbo_range_floors_to_dwords_nulls_sub_dword_and_caps_at_max() {
        for r in [0, 1, 2, 3] {
            assert_eq!(floor_set0_ssbo_range(r), None, "range {r}");
        }
        for (raw, want) in [
            (4, 4),
            (5, 4),
            (6, 4),
            (7, 4),
            (8, 8),
            (11, 8),
            (MAX_SET0_SSBO_RANGE, MAX_SET0_SSBO_RANGE),
            (MAX_SET0_SSBO_RANGE + 4, MAX_SET0_SSBO_RANGE),
            (u64::from(u32::MAX), MAX_SET0_SSBO_RANGE),
            (u64::MAX, MAX_SET0_SSBO_RANGE),
        ] {
            assert_eq!(floor_set0_ssbo_range(raw), Some(want), "range {raw:#x}");
        }

        let mut bindings = vec![
            gpu::Set0Binding {
                binding: spv::BIND_STORAGE_BUFFER,
                ty: vk::DescriptorType::STORAGE_BUFFER,
                slots: vec![
                    gpu::Set0Desc::Buffer { buf: 8, offset: 0, range: 3 },
                    gpu::Set0Desc::Buffer { buf: 8, offset: 0, range: 6 },
                    gpu::Set0Desc::Buffer { buf: 8, offset: 0, range: u64::from(u32::MAX) },
                    gpu::Set0Desc::Null,
                ],
            },
            gpu::Set0Binding {
                binding: spv::BIND_UNIFORM_TEXEL,
                ty: vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
                slots: vec![gpu::Set0Desc::Texel {
                    buf: 8,
                    offset: 0,
                    range: 6,
                    format: vk::Format::R16_UINT,
                }],
            },
        ];
        normalize_set0_ssbo_ranges(&mut bindings);
        assert_eq!(
            bindings[0].slots,
            vec![
                gpu::Set0Desc::Null,
                gpu::Set0Desc::Buffer { buf: 8, offset: 0, range: 4 },
                gpu::Set0Desc::Buffer { buf: 8, offset: 0, range: MAX_SET0_SSBO_RANGE },
                gpu::Set0Desc::Null,
            ]
        );
        assert_eq!(
            bindings[1].slots,
            vec![gpu::Set0Desc::Texel {
                buf: 8,
                offset: 0,
                range: 6,
                format: vk::Format::R16_UINT,
            }]
        );
    }

    #[test]
    fn d3_ssbo_admission_checks_every_hardware_gate() {
        let ok = D3SsboFacts {
            pipeline_robustness_supported: true,
            has_robustness2_ext: true,
            robust_buffer_access2_supported: true,
            null_descriptor_supported: true,
            robust_storage_buffer_access_size_alignment: 4,
            robust_buffer_access_update_after_bind: true,
        };
        assert_eq!(admit_d3_ssbo(&ok), Ok(()));
        assert_eq!(admit_d3_ssbo(&D3SsboFacts { robust_storage_buffer_access_size_alignment: 1, ..ok }), Ok(()));
        assert!(admit_d3_ssbo(&D3SsboFacts { pipeline_robustness_supported: false, ..ok }).is_err());
        assert!(admit_d3_ssbo(&D3SsboFacts { has_robustness2_ext: false, ..ok }).is_err());
        assert!(admit_d3_ssbo(&D3SsboFacts { robust_buffer_access2_supported: false, ..ok }).is_err());
        assert!(admit_d3_ssbo(&D3SsboFacts { null_descriptor_supported: false, ..ok }).is_err());
        assert!(admit_d3_ssbo(&D3SsboFacts { robust_storage_buffer_access_size_alignment: 0, ..ok }).is_err());
        assert!(admit_d3_ssbo(&D3SsboFacts { robust_storage_buffer_access_size_alignment: 8, ..ok }).is_err());
        assert!(admit_d3_ssbo(&D3SsboFacts { robust_buffer_access_update_after_bind: false, ..ok }).is_err());

        let info = ssbo_pipeline_robustness_info();
        assert_eq!(info.storage_buffers, vk::PipelineRobustnessBufferBehaviorEXT::ROBUST_BUFFER_ACCESS_2);
        assert_eq!(info.uniform_buffers, vk::PipelineRobustnessBufferBehaviorEXT::DEVICE_DEFAULT);
        assert_eq!(info.vertex_inputs, vk::PipelineRobustnessBufferBehaviorEXT::DEVICE_DEFAULT);
        assert_eq!(info.images, vk::PipelineRobustnessImageBehaviorEXT::DEVICE_DEFAULT);
    }

    fn fp_probe_readback(overrides: &[(u8, u32)]) -> Readback {
        use crate::capture::{TOTAL_LANES, init_output_buffer, lane_record_offset, vgpr_slot_offset};
        let mut bytes = init_output_buffer(u32::from(TOTAL_LANES));
        for lane in 0..TOTAL_LANES {
            let mut write = |field_off: u32, val: u32| {
                let at = lane_record_offset(lane, field_off) as usize;
                bytes[at..at + 4].copy_from_slice(&val.to_le_bytes());
            };
            write(CASE_TAG_OFFSET, FP_TAG);
            write(LOCAL_ID_OFFSET, u32::from(lane));
            write(COMPLETION_OFFSET, COMPLETION_SENTINEL);
            for slot in 0..16u8 {
                write(vgpr_slot_offset(slot), 0);
            }
            write(vgpr_slot_offset(PROBE_FMA_SLOT), PROBE_MUL_ADD_CONTRACTED_BITS);
            write(vgpr_slot_offset(PROBE_MUL_ADD_SLOT), crate::inputs::F32_POS_ZERO);
            for &(slot, val) in overrides {
                write(vgpr_slot_offset(slot), val);
            }
        }
        Readback {
            regions: [(RegionName::Output, bytes)].into(),
            ..Default::default()
        }
    }

    #[test]
    fn fp_environment_strict_rejects_contracted_mul_add() {
        assert_eq!(
            f32::from_bits(crate::inputs::F32_ABOVE_ONE)
                .mul_add(
                    f32::from_bits(crate::inputs::F32_BELOW_ONE),
                    f32::from_bits(crate::inputs::F32_NEG_ONE),
                )
                .to_bits(),
            PROBE_MUL_ADD_CONTRACTED_BITS,
        );
        let case = fp_case().unwrap();
        let reference = fp_probe_readback(&[]);
        let exact = fp_probe_readback(&[(PROBE_MUL_ADD_SLOT, crate::inputs::F32_POS_ZERO)]);
        let contracted = fp_probe_readback(&[(PROBE_MUL_ADD_SLOT, PROBE_MUL_ADD_CONTRACTED_BITS)]);

        let ok = compare_fp_environment(selector::FloatCompare::Strict, &case, &reference, None, &exact);
        assert!(ok.mismatches.is_empty(), "{:?}", ok.mismatches);
        assert_eq!(ok.nv_observation_accepts, 0);

        let err = compare_fp_environment(selector::FloatCompare::Strict, &case, &reference, None, &contracted);
        assert_eq!(err.mismatches.len(), 64);
        assert!(err.mismatches.iter().all(|m| m.field == "mul_add"));
        assert_eq!(err.nv_observation_accepts, 0);
    }

    #[test]
    fn fp_environment_nv_observation_accepts_only_contracted_mul_add() {
        let case = fp_case().unwrap();
        let reference = fp_probe_readback(&[]);
        let denorm = fp_probe_readback(&[]);
        let policy = selector::FloatCompare::NvObservation;

        let exact = fp_probe_readback(&[(PROBE_MUL_ADD_SLOT, crate::inputs::F32_POS_ZERO)]);
        let ok_exact = compare_fp_environment(policy, &case, &reference, Some(&denorm), &exact);
        assert!(ok_exact.mismatches.is_empty(), "{:?}", ok_exact.mismatches);
        assert_eq!(ok_exact.nv_observation_accepts, 0);

        let contracted = fp_probe_readback(&[(PROBE_MUL_ADD_SLOT, PROBE_MUL_ADD_CONTRACTED_BITS)]);
        let ok_contracted = compare_fp_environment(policy, &case, &reference, Some(&denorm), &contracted);
        assert!(ok_contracted.mismatches.is_empty(), "{:?}", ok_contracted.mismatches);
        assert_eq!(ok_contracted.nv_observation_accepts, 64);

        let wrong_mul_add = fp_probe_readback(&[(PROBE_MUL_ADD_SLOT, crate::inputs::F32_ONE)]);
        let err_mul_add = compare_fp_environment(policy, &case, &reference, Some(&denorm), &wrong_mul_add);
        assert_eq!(err_mul_add.mismatches.len(), 64);
        assert!(err_mul_add.mismatches.iter().all(|m| m.field == "mul_add"));
        assert_eq!(err_mul_add.nv_observation_accepts, 0);

        let wrong_fma = fp_probe_readback(&[
            (PROBE_FMA_SLOT, crate::inputs::F32_POS_ZERO),
            (PROBE_MUL_ADD_SLOT, PROBE_MUL_ADD_CONTRACTED_BITS),
        ]);
        let err_fma = compare_fp_environment(policy, &case, &reference, Some(&denorm), &wrong_fma);
        assert_eq!(err_fma.mismatches.len(), 64);
        assert!(err_fma.mismatches.iter().all(|m| m.field == "fma"));

        let wrong_signed_zero = fp_probe_readback(&[(10, crate::inputs::F32_NEG_ZERO)]);
        let err_sz = compare_fp_environment(policy, &case, &reference, Some(&denorm), &wrong_signed_zero);
        assert_eq!(err_sz.mismatches.len(), 64);
        assert!(err_sz.mismatches.iter().all(|m| m.field == "signed_zero"));

        let bad_ref = fp_probe_readback(&[(PROBE_FMA_SLOT, crate::inputs::F32_ONE)]);
        let bad_actual = fp_probe_readback(&[
            (PROBE_FMA_SLOT, crate::inputs::F32_ONE),
            (PROBE_MUL_ADD_SLOT, crate::inputs::F32_ONE),
        ]);
        let err_ref = compare_fp_environment(policy, &case, &bad_ref, Some(&bad_ref), &bad_actual);
        assert_eq!(err_ref.mismatches.len(), 64);
        assert!(err_ref.mismatches.iter().all(|m| m.field == "mul_add"));
    }
}
struct R64DeviceState {
    caps: gpu::SpirvExtCaps,
    _instance: Instance,
    device: ash::Device,
    queue: vk::Queue,
    family: u32,
    memory: vk::PhysicalDeviceMemoryProperties,
    pipeline_cache: gpu::PersistentPipelineCache,
    poisoned: bool,
}

impl Drop for R64DeviceState {
    fn drop(&mut self) {
        if !self.poisoned {
            self.pipeline_cache.flush(&self.device);
        }
        self.pipeline_cache.destroy(&self.device);
        unsafe { self.device.destroy_device(None) };
    }
}

#[derive(Debug)]
struct R64QuarantineRecord {
    address: usize,
    reason: String,
}

static R64_QUARANTINE: Mutex<Vec<R64QuarantineRecord>> = Mutex::new(Vec::new());

enum R64AtomicDevice {
    Ready(Box<R64DeviceState>),
    Poisoned(String),
}

struct R64InFlightGuard<'a> {
    slot: &'a mut R64AtomicDevice,
    state: Option<Box<R64DeviceState>>,
    submission: Option<AtomicSubmission>,
}

impl<'a> R64InFlightGuard<'a> {
    fn arm(slot: &'a mut R64AtomicDevice, submission: AtomicSubmission) -> Self {
        let pending = R64AtomicDevice::Poisoned("unwind during R64 submission".into());
        let R64AtomicDevice::Ready(state) = std::mem::replace(slot, pending) else {
            unreachable!()
        };
        Self {
            slot,
            state: Some(state),
            submission: Some(submission),
        }
    }

    fn state(&self) -> &R64DeviceState {
        self.state.as_deref().unwrap()
    }

    fn submission(&self) -> &AtomicSubmission {
        self.submission.as_ref().unwrap()
    }

    fn retire_ok(mut self) {
        drop(self.submission.take());
        *self.slot = R64AtomicDevice::Ready(self.state.take().unwrap());
    }

    fn retire_device_lost(mut self, reason: String) {
        *self.slot = R64AtomicDevice::Poisoned(reason);
        drop(self.submission.take());
        if let Some(state) = self.state.as_deref_mut() {
            state.poisoned = true;
        }
        drop(self.state.take());
    }

    fn quarantine(mut self, reason: String) {
        *self.slot = R64AtomicDevice::Poisoned(reason.clone());
        Self::leak_live(self.state.take(), self.submission.take(), reason);
    }

    fn leak_live(
        state: Option<Box<R64DeviceState>>,
        submission: Option<AtomicSubmission>,
        reason: String,
    ) {
        if state.is_some() || submission.is_some() {
            // Live GPU work is unretired; leaking avoids VUID-vkDestroyCommandPool-commandPool-00041.
            let address = std::ptr::from_mut(Box::leak(Box::new((state, submission)))) as usize;
            R64_QUARANTINE
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(R64QuarantineRecord { address, reason });
        }
    }
}

impl Drop for R64InFlightGuard<'_> {
    fn drop(&mut self) {
        if self.state.is_some() || self.submission.is_some() {
            let reason = match self.slot {
                R64AtomicDevice::Poisoned(r) => r.clone(),
                R64AtomicDevice::Ready(_) => "unretired R64 submission dropped".into(),
            };
            Self::leak_live(self.state.take(), self.submission.take(), reason);
        }
    }
}

struct AtomicSubmission {
    device: ash::Device,
    pool: vk::CommandPool,
    fence: vk::Fence,
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    descriptor_pool: vk::DescriptorPool,
    set_layout: vk::DescriptorSetLayout,
    image: vk::Image,
    view: vk::ImageView,
    image_mem: vk::DeviceMemory,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
}

impl AtomicSubmission {
    fn new(device: &ash::Device) -> Self {
        Self {
            device: device.clone(),
            pool: vk::CommandPool::null(),
            fence: vk::Fence::null(),
            pipeline: vk::Pipeline::null(),
            layout: vk::PipelineLayout::null(),
            descriptor_pool: vk::DescriptorPool::null(),
            set_layout: vk::DescriptorSetLayout::null(),
            image: vk::Image::null(),
            view: vk::ImageView::null(),
            image_mem: vk::DeviceMemory::null(),
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
        }
    }
}

impl Drop for AtomicSubmission {
    fn drop(&mut self) {
        let d = &self.device;
        unsafe {
            d.destroy_command_pool(self.pool, None);
            d.destroy_fence(self.fence, None);
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.descriptor_pool, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            d.destroy_image_view(self.view, None);
            d.destroy_image(self.image, None);
            d.free_memory(self.image_mem, None);
            d.destroy_buffer(self.buffer, None);
            d.free_memory(self.memory, None);
        }
    }
}

impl R64AtomicDevice {
    fn open(meta: &VkDeviceMeta) -> Result<Self, Failure> {
        let instance = Instance::open()?;
        let devices = instance.enumerate()?;
        let mut matches = devices.iter().filter(|(_, m)| {
            m.uuid == meta.uuid
                && m.pci_bdf == meta.pci_bdf
                && m.driver_id == meta.driver_id
                && m.driver_version == meta.driver_version
                && m.device_id == meta.device_id
                && m.vendor_id == meta.vendor_id
        });
        let &(pd, _) = matches
            .next()
            .ok_or_else(|| preflight("R64 device vanished"))?;
        if matches.next().is_some() {
            return Err(preflight("ambiguous R64 identity"));
        }
        let api = &instance.api;
        let family = unsafe { api.get_physical_device_queue_family_properties(pd) }
            .iter()
            .position(|p| p.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .ok_or_else(|| preflight("no R64 compute queue"))? as u32;
        let memory = unsafe { api.get_physical_device_memory_properties(pd) };
        let format = unsafe { api.get_physical_device_format_properties(pd, vk::Format::R64_UINT) };
        let required = vk::FormatFeatureFlags::STORAGE_IMAGE
            | vk::FormatFeatureFlags::STORAGE_IMAGE_ATOMIC
            | vk::FormatFeatureFlags::TRANSFER_SRC
            | vk::FormatFeatureFlags::TRANSFER_DST;
        if !format.optimal_tiling_features.contains(required) {
            return Err(preflight(format!(
                "R64_UINT atomic image unsupported on {}",
                meta.name
            )));
        }
        let priorities = [1.0];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities)];
        let exts = unsafe { api.enumerate_device_extension_properties(pd) }.map_err(preflight)?;
        let has_ext = |target: &std::ffi::CStr| {
            exts.iter()
                .any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == target))
        };
        let has_max_reconv_ext = has_ext(vk::KHR_SHADER_MAXIMAL_RECONVERGENCE_NAME);
        let has_quad_ctrl_ext = has_ext(vk::KHR_SHADER_QUAD_CONTROL_NAME);
        let mut q_max_reconv = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default();
        let mut q_quad_ctrl = vk::PhysicalDeviceShaderQuadControlFeaturesKHR::default();
        if has_max_reconv_ext || has_quad_ctrl_ext {
            let mut q_features = vk::PhysicalDeviceFeatures2::default();
            if has_max_reconv_ext {
                q_features = q_features.push_next(&mut q_max_reconv);
            }
            if has_quad_ctrl_ext {
                q_features = q_features.push_next(&mut q_quad_ctrl);
            }
            unsafe { api.get_physical_device_features2(pd, &mut q_features) };
        }
        let maximal_reconvergence =
            has_max_reconv_ext && q_max_reconv.shader_maximal_reconvergence == vk::TRUE;
        let quad_control = maximal_reconvergence
            && has_quad_ctrl_ext
            && q_quad_ctrl.shader_quad_control == vk::TRUE;
        let mut names = vec![
            vk::EXT_SHADER_IMAGE_ATOMIC_INT64_NAME.as_ptr(),
            vk::EXT_ROBUSTNESS2_NAME.as_ptr(),
        ];
        let mut max_reconv = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default()
            .shader_maximal_reconvergence(true);
        let mut quad_ctrl =
            vk::PhysicalDeviceShaderQuadControlFeaturesKHR::default().shader_quad_control(true);
        let mut r64 = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default()
            .shader_image_int64_atomics(true);
        let mut robust = vk::PhysicalDeviceRobustness2FeaturesEXT::default()
            .null_descriptor(true)
            .robust_image_access2(true)
            .robust_buffer_access2(true);
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(true)
            .vulkan_memory_model(true)
            .vulkan_memory_model_device_scope(true)
            .runtime_descriptor_array(true)
            .shader_storage_image_array_non_uniform_indexing(true);
        let mut q_v13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut q_f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut q_v13);
        unsafe { api.get_physical_device_features2(pd, &mut q_f2) };
        let zero_init_workgroup_memory = q_v13.shader_zero_initialize_workgroup_memory == vk::TRUE;
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default()
            .subgroup_size_control(true)
            .compute_full_subgroups(true)
            .synchronization2(true)
            .shader_zero_initialize_workgroup_memory(zero_init_workgroup_memory);
        let base = vk::PhysicalDeviceFeatures::default()
            .shader_int64(true)
            .shader_storage_image_array_dynamic_indexing(true)
            .shader_storage_image_extended_formats(true)
            .robust_buffer_access(true);
        let mut info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_features(&base)
            .push_next(&mut v12)
            .push_next(&mut v13)
            .push_next(&mut robust)
            .push_next(&mut r64);
        if maximal_reconvergence {
            names.push(vk::KHR_SHADER_MAXIMAL_RECONVERGENCE_NAME.as_ptr());
            info = info.push_next(&mut max_reconv);
        }
        if quad_control {
            names.push(vk::KHR_SHADER_QUAD_CONTROL_NAME.as_ptr());
            info = info.push_next(&mut quad_ctrl);
        }
        info = info.enabled_extension_names(&names);
        let device = unsafe { api.create_device(pd, &info, None) }
            .map_err(|e| preflight(format!("R64 device for {}: {e:?}", meta.name)))?;
        let props = unsafe { api.get_physical_device_properties(pd) };
        let pipeline_cache = gpu::PersistentPipelineCache::open(
            &device,
            gpu::PipelineCacheKey::from_props(&props),
            "gfx1036_isa_matrix_r64",
        );
        let queue = unsafe { device.get_device_queue(family, 0) };
        Ok(Self::Ready(Box::new(R64DeviceState {
            caps: gpu::SpirvExtCaps { maximal_reconvergence, quad_control, zero_init_workgroup_memory, ..Default::default() },
            _instance: instance,
            device,
            queue,
            family,
            memory,
            pipeline_cache,
            poisoned: false,
        })))
    }

    fn run(
        &mut self,
        job: &gpu::CorpusJob<'_>,
        image: &ImageSpec,
        full: bool,
    ) -> Result<gpu::CorpusReadback, Failure> {
        if let Self::Poisoned(reason) = self {
            return Err(submission_error(format!("R64 device poisoned: {reason}")));
        }
        let [binding] = job.set0.as_slice() else {
            return Err(preflight("expected a single R64 binding"));
        };
        if binding.binding != spv::BIND_STORAGE_IMAGE
            || binding.ty != vk::DescriptorType::STORAGE_IMAGE
            || !job.samplers.is_empty()
            || !binding.slots.contains(&gpu::Set0Desc::Image { image: 0 })
            || !binding
                .slots
                .iter()
                .all(|s| matches!(s, gpu::Set0Desc::Null | gpu::Set0Desc::Image { image: 0 }))
            || image.shape != ImageShape::Dim2D
            || image.mips != 1
            || image.depth_or_layers != 1
            || image.canonical_texels.len() != image.width as usize * image.height as usize * 8
        {
            return Err(preflight("unsupported R64 atomic resource shape"));
        }
        let mut offsets = Vec::new();
        let mut end = 0usize;
        for buffer in &job.buffers {
            offsets.push(end);
            end += buffer.len().next_multiple_of(256);
        }
        let size = end + image.canonical_texels.len();
        let (owned, cmd, mapped) = {
            let Self::Ready(state) = self else {
                unreachable!()
            };
            let mut owned = AtomicSubmission::new(&state.device);
            match state.record(&mut owned, job, image, full, &offsets, size, end) {
                Ok((cmd, ptr)) => (owned, cmd, ptr),
                Err(e) => {
                    drop(owned);
                    if e == vk::Result::ERROR_DEVICE_LOST {
                        if let Self::Ready(state) = self {
                            state.poisoned = true;
                        }
                        *self = Self::Poisoned(format!("R64 record: {e:?}"));
                    }
                    return Err(submission_error(format!("R64 submission: {e:?}")));
                }
            }
        };
        let guard = R64InFlightGuard::arm(self, owned);
        let cmds = [cmd];
        let submit_res = unsafe {
            guard.state().device.queue_submit(
                guard.state().queue,
                &[vk::SubmitInfo::default().command_buffers(&cmds)],
                guard.submission().fence,
            )
        };
        if let Err(e) = submit_res {
            let detail = format!("R64 queue_submit (poisoned): {e:?}");
            if e == vk::Result::ERROR_DEVICE_LOST {
                guard.retire_device_lost(detail.clone());
            } else {
                guard.quarantine(detail.clone());
            }
            return Err(submission_error(detail));
        }
        let wait_res = unsafe {
            guard.state().device.wait_for_fences(
                &[guard.submission().fence],
                true,
                gpu::FENCE_TIMEOUT_NS,
            )
        };
        if let Err(e) = wait_res {
            let detail = format!("wait: R64 {e:?}");
            if e == vk::Result::ERROR_DEVICE_LOST {
                guard.retire_device_lost(detail.clone());
            } else {
                guard.quarantine(detail.clone());
            }
            return Err(submission_error(detail));
        }
        let bytes = unsafe { std::slice::from_raw_parts(mapped, size) };
        let readback = gpu::CorpusReadback {
            buffers: job
                .buffers
                .iter()
                .zip(offsets)
                .map(|(b, start)| bytes[start..start + b.len()].to_vec())
                .collect(),
            images: vec![Some(bytes[end..].to_vec())],
        };
        guard
            .state()
            .pipeline_cache
            .maybe_flush_periodic(&guard.state().device);
        guard.retire_ok();
        Ok(readback)
    }
}

impl R64DeviceState {
    fn allocate(
        &self,
        req: vk::MemoryRequirements,
        host: bool,
    ) -> Result<vk::DeviceMemory, vk::Result> {
        let want = if host {
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
        } else {
            vk::MemoryPropertyFlags::DEVICE_LOCAL
        };
        let ty = (0..self.memory.memory_type_count)
            .find(|&n| {
                req.memory_type_bits & (1 << n) != 0
                    && self.memory.memory_types[n as usize]
                        .property_flags
                        .contains(want)
            })
            .ok_or(vk::Result::ERROR_FEATURE_NOT_PRESENT)?;
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(ty);
        if host {
            info = info.push_next(&mut flags);
        }
        unsafe { self.device.allocate_memory(&info, None) }
    }

    #[allow(clippy::too_many_arguments)]
    fn record(
        &self,
        o: &mut AtomicSubmission,
        job: &gpu::CorpusJob<'_>,
        im: &ImageSpec,
        full: bool,
        offsets: &[usize],
        size: usize,
        staging: usize,
    ) -> Result<(vk::CommandBuffer, *const u8), vk::Result> {
        let d = &self.device;
        let extent = vk::Extent3D {
            width: im.width,
            height: im.height,
            depth: 1,
        };
        let format = vk::Format::R64_UINT;
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        unsafe {
            let usage = vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                | vk::BufferUsageFlags::STORAGE_BUFFER;
            o.buffer = d.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size as u64)
                    .usage(usage),
                None,
            )?;
            o.memory = self.allocate(d.get_buffer_memory_requirements(o.buffer), true)?;
            d.bind_buffer_memory(o.buffer, o.memory, 0)?;
            let ptr = d
                .map_memory(o.memory, 0, size as u64, vk::MemoryMapFlags::empty())?
                .cast::<u8>();
            // Zero-initialize the entire mapped range including 256-byte alignment gaps before slicing.
            std::ptr::write_bytes(ptr, 0, size);
            let base = d.get_buffer_device_address(
                &vk::BufferDeviceAddressInfo::default().buffer(o.buffer),
            );
            let address =
                |idx: usize, offset: u64| (base + offsets[idx] as u64 + offset).to_le_bytes();
            let bytes = std::slice::from_raw_parts_mut(ptr, size);
            for (b, &at) in job.buffers.iter().zip(offsets) {
                bytes[at..at + b.len()].copy_from_slice(b);
            }
            for p in &job.ptrs {
                let at = offsets[p.buf] + p.at;
                bytes[at..at + 8].copy_from_slice(&address(p.target, p.offset));
                if let Some(n) = p.size {
                    bytes[at + 8..at + 12].copy_from_slice(&n.to_le_bytes());
                }
            }
            bytes[staging..].copy_from_slice(&im.canonical_texels);
            let mut push = job.push;
            for &(at, idx, offset) in &job.push_ptrs {
                push[at..at + 8].copy_from_slice(&address(idx, offset));
            }
            let usage = vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST;
            let image = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(extent)
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(usage);
            o.image = d.create_image(&image, None)?;
            o.image_mem = self.allocate(d.get_image_memory_requirements(o.image), false)?;
            d.bind_image_memory(o.image, o.image_mem, 0)?;
            o.view = d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(o.image)
                    .format(format)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .subresource_range(range),
                None,
            )?;
            let set = self.pipeline(o, job, full)?;
            o.pool = d.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(self.family),
                None,
            )?;
            o.fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(o.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0];
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            let copy = [vk::BufferImageCopy::default()
                .buffer_offset(staging as u64)
                .image_extent(extent)
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1),
                )];
            use vk::{AccessFlags2 as Access, ImageLayout as Layout, PipelineStageFlags2 as Stage};
            let barrier = |old, new, src, read, dst, write| {
                let barriers = [vk::ImageMemoryBarrier2::default()
                    .image(o.image)
                    .subresource_range(range)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .old_layout(old)
                    .new_layout(new)
                    .src_stage_mask(src)
                    .src_access_mask(read)
                    .dst_stage_mask(dst)
                    .dst_access_mask(write)];
                d.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&barriers),
                );
            };
            barrier(
                Layout::UNDEFINED,
                Layout::TRANSFER_DST_OPTIMAL,
                Stage::NONE,
                Access::NONE,
                Stage::COPY,
                Access::TRANSFER_WRITE,
            );
            d.cmd_copy_buffer_to_image(cmd, o.buffer, o.image, Layout::TRANSFER_DST_OPTIMAL, &copy);
            barrier(
                Layout::TRANSFER_DST_OPTIMAL,
                Layout::GENERAL,
                Stage::COPY,
                Access::TRANSFER_WRITE,
                Stage::COMPUTE_SHADER,
                Access::SHADER_READ | Access::SHADER_WRITE,
            );
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, o.pipeline);
            d.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                o.layout,
                0,
                &[set],
                &[],
            );
            d.cmd_push_constants(cmd, o.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            d.cmd_dispatch(cmd, job.groups[0], job.groups[1], job.groups[2]);
            barrier(
                Layout::GENERAL,
                Layout::TRANSFER_SRC_OPTIMAL,
                Stage::COMPUTE_SHADER,
                Access::SHADER_WRITE,
                Stage::COPY,
                Access::TRANSFER_READ,
            );
            d.cmd_copy_image_to_buffer(cmd, o.image, Layout::TRANSFER_SRC_OPTIMAL, o.buffer, &copy);
            let host = [vk::MemoryBarrier2::default()
                .src_stage_mask(Stage::COPY | Stage::COMPUTE_SHADER)
                .src_access_mask(Access::TRANSFER_WRITE | Access::SHADER_WRITE)
                .dst_stage_mask(Stage::HOST)
                .dst_access_mask(Access::HOST_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&host));
            d.end_command_buffer(cmd)?;
            Ok((cmd, ptr.cast_const()))
        }
    }

    fn pipeline(
        &self,
        o: &mut AtomicSubmission,
        job: &gpu::CorpusJob<'_>,
        full: bool,
    ) -> Result<vk::DescriptorSet, vk::Result> {
        let d = &self.device;
        let b = &job.set0[0];
        let count = b.slots.len() as u32;
        let cs = vk::ShaderStageFlags::COMPUTE;
        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(b.binding)
            .descriptor_type(b.ty)
            .descriptor_count(count)
            .stage_flags(cs)];
        unsafe {
            o.set_layout = d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            let layouts = [o.set_layout];
            let sizes = [vk::DescriptorPoolSize {
                ty: b.ty,
                descriptor_count: count,
            }];
            o.descriptor_pool = d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&sizes),
                None,
            )?;
            let set = d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(o.descriptor_pool)
                    .set_layouts(&layouts),
            )?[0];
            let images: Vec<_> = b
                .slots
                .iter()
                .map(|slot| {
                    vk::DescriptorImageInfo::default()
                        .image_layout(vk::ImageLayout::GENERAL)
                        .image_view(if *slot == gpu::Set0Desc::Null {
                            vk::ImageView::null()
                        } else {
                            o.view
                        })
                })
                .collect();
            d.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(b.binding)
                    .descriptor_type(b.ty)
                    .image_info(&images)],
                &[],
            );
            let push = [vk::PushConstantRange::default()
                .stage_flags(cs)
                .size(gpu::PUSH_BYTES)];
            o.layout = d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts)
                    .push_constant_ranges(&push),
                None,
            )?;
            let words: Vec<_> = job
                .spirv
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            let module =
                d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?;
            let mut required = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(job.required_subgroup_size.unwrap());
            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(cs)
                .module(module)
                .name(c"main")
                .push_next(&mut required);
            if full {
                stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
            }
            let info = [vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(o.layout)];
            let result = d.create_compute_pipelines(self.pipeline_cache.for_create(), &info, None);
            d.destroy_shader_module(module, None);
            o.pipeline = result.map_err(|(pipelines, e)| {
                for p in pipelines {
                    d.destroy_pipeline(p, None);
                }
                e
            })?[0];
            Ok(set)
        }
    }
}

struct D3DeviceState {
    caps: gpu::SpirvExtCaps,
    device_wide_robust_buffer_access: bool,
    device_wide_robust_buffer_access2: bool,
    pipeline_robustness_ssbo2: bool,
    min_ssbo_align: usize,
    _instance: Instance,
    device: ash::Device,
    queue: vk::Queue,
    family: u32,
    memory: vk::PhysicalDeviceMemoryProperties,
    pipeline_cache: gpu::PersistentPipelineCache,
    poisoned: bool,
}

impl Drop for D3DeviceState {
    fn drop(&mut self) {
        if !self.poisoned {
            self.pipeline_cache.flush(&self.device);
        }
        self.pipeline_cache.destroy(&self.device);
        unsafe { self.device.destroy_device(None) };
    }
}

#[derive(Debug)]
struct D3QuarantineRecord {
    address: usize,
    reason: String,
}

static D3_QUARANTINE: Mutex<Vec<D3QuarantineRecord>> = Mutex::new(Vec::new());

enum D3SsboDevice {
    Ready(Box<D3DeviceState>),
    Poisoned(String),
}

struct D3InFlightGuard<'a> {
    slot: &'a mut D3SsboDevice,
    state: Option<Box<D3DeviceState>>,
    submission: Option<D3Submission>,
}

impl<'a> D3InFlightGuard<'a> {
    fn arm(slot: &'a mut D3SsboDevice, submission: D3Submission) -> Self {
        let pending = D3SsboDevice::Poisoned("unwind during D3 submission".into());
        let D3SsboDevice::Ready(state) = std::mem::replace(slot, pending) else {
            unreachable!()
        };
        Self {
            slot,
            state: Some(state),
            submission: Some(submission),
        }
    }

    fn state(&self) -> &D3DeviceState {
        self.state.as_deref().unwrap()
    }

    fn submission(&self) -> &D3Submission {
        self.submission.as_ref().unwrap()
    }

    fn retire_ok(mut self) {
        drop(self.submission.take());
        *self.slot = D3SsboDevice::Ready(self.state.take().unwrap());
    }

    fn retire_device_lost(mut self, reason: String) {
        *self.slot = D3SsboDevice::Poisoned(reason);
        drop(self.submission.take());
        if let Some(state) = self.state.as_deref_mut() {
            state.poisoned = true;
        }
        drop(self.state.take());
    }

    fn quarantine(mut self, reason: String) {
        *self.slot = D3SsboDevice::Poisoned(reason.clone());
        Self::leak_live(self.state.take(), self.submission.take(), reason);
    }

    fn leak_live(
        state: Option<Box<D3DeviceState>>,
        submission: Option<D3Submission>,
        reason: String,
    ) {
        if state.is_some() || submission.is_some() {
            let address = std::ptr::from_mut(Box::leak(Box::new((state, submission)))) as usize;
            D3_QUARANTINE
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(D3QuarantineRecord { address, reason });
        }
    }
}

impl Drop for D3InFlightGuard<'_> {
    fn drop(&mut self) {
        if self.state.is_some() || self.submission.is_some() {
            let reason = match self.slot {
                D3SsboDevice::Poisoned(r) => r.clone(),
                D3SsboDevice::Ready(_) => "unretired D3 submission dropped".into(),
            };
            Self::leak_live(self.state.take(), self.submission.take(), reason);
        }
    }
}

struct D3Submission {
    device: ash::Device,
    pool: vk::CommandPool,
    fence: vk::Fence,
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    descriptor_pool: vk::DescriptorPool,
    set_layout: vk::DescriptorSetLayout,
    buffer_views: Vec<vk::BufferView>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
}

impl D3Submission {
    fn new(device: &ash::Device) -> Self {
        Self {
            device: device.clone(),
            pool: vk::CommandPool::null(),
            fence: vk::Fence::null(),
            pipeline: vk::Pipeline::null(),
            layout: vk::PipelineLayout::null(),
            descriptor_pool: vk::DescriptorPool::null(),
            set_layout: vk::DescriptorSetLayout::null(),
            buffer_views: Vec::new(),
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
        }
    }
}

impl Drop for D3Submission {
    fn drop(&mut self) {
        let d = &self.device;
        unsafe {
            d.destroy_command_pool(self.pool, None);
            d.destroy_fence(self.fence, None);
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.descriptor_pool, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            for view in self.buffer_views.drain(..) {
                d.destroy_buffer_view(view, None);
            }
            d.destroy_buffer(self.buffer, None);
            d.free_memory(self.memory, None);
        }
    }
}

impl D3SsboDevice {
    fn open(meta: &VkDeviceMeta) -> Result<Self, Failure> {
        meta.d3_ssbo_admitted().map_err(|reason| {
            preflight(format!("D3 SSBO pipeline robustness unsupported on {}: {reason}", meta.name))
        })?;
        let instance = Instance::open()?;
        let devices = instance.enumerate()?;
        let mut matches = devices.iter().filter(|(_, m)| {
            m.uuid == meta.uuid
                && m.pci_bdf == meta.pci_bdf
                && m.driver_id == meta.driver_id
                && m.driver_version == meta.driver_version
                && m.device_id == meta.device_id
                && m.vendor_id == meta.vendor_id
        });
        let &(pd, _) = matches
            .next()
            .ok_or_else(|| preflight("D3 device vanished"))?;
        if matches.next().is_some() {
            return Err(preflight("ambiguous D3 identity"));
        }
        let api = &instance.api;
        let family = unsafe { api.get_physical_device_queue_family_properties(pd) }
            .iter()
            .position(|p| p.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .ok_or_else(|| preflight("no D3 compute queue"))? as u32;
        let memory = unsafe { api.get_physical_device_memory_properties(pd) };
        let props = unsafe { api.get_physical_device_properties(pd) };
        let min_ssbo_align = (props.limits.min_storage_buffer_offset_alignment as usize)
            .max(props.limits.min_texel_buffer_offset_alignment as usize)
            .max(256)
            .next_power_of_two();
        let exts = unsafe { api.enumerate_device_extension_properties(pd) }.map_err(preflight)?;
        let has_ext = |target: &std::ffi::CStr| {
            exts.iter()
                .any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == target))
        };
        let has_max_reconv_ext = has_ext(vk::KHR_SHADER_MAXIMAL_RECONVERGENCE_NAME);
        let has_quad_ctrl_ext = has_ext(vk::KHR_SHADER_QUAD_CONTROL_NAME);
        let (mut base, mut v11, mut v12, mut v13, q_max_reconv, q_quad_ctrl) = {
            let mut v11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut v13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut q_max_reconv = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default();
            let mut q_quad_ctrl = vk::PhysicalDeviceShaderQuadControlFeaturesKHR::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut v11)
                .push_next(&mut v12)
                .push_next(&mut v13);
            if has_max_reconv_ext {
                f2 = f2.push_next(&mut q_max_reconv);
            }
            if has_quad_ctrl_ext {
                f2 = f2.push_next(&mut q_quad_ctrl);
            }
            unsafe { api.get_physical_device_features2(pd, &mut f2) };
            (f2.features, v11, v12, v13, q_max_reconv, q_quad_ctrl)
        };
        v11.p_next = std::ptr::null_mut();
        v12.p_next = std::ptr::null_mut();
        v13.p_next = std::ptr::null_mut();
        // Force device-wide robustBufferAccess/robustBufferAccess2 OFF so per-pipeline D3 RBA2 does the bounds work.
        base.robust_buffer_access = vk::FALSE;
        v13.robust_image_access = vk::FALSE;
        let maximal_reconvergence =
            has_max_reconv_ext && q_max_reconv.shader_maximal_reconvergence == vk::TRUE;
        let quad_control = maximal_reconvergence
            && has_quad_ctrl_ext
            && q_quad_ctrl.shader_quad_control == vk::TRUE;
        let mut names = vec![
            vk::EXT_ROBUSTNESS2_NAME.as_ptr(),
            vk::EXT_PIPELINE_ROBUSTNESS_NAME.as_ptr(),
        ];
        let mut r2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default()
            .null_descriptor(true)
            .robust_buffer_access2(false)
            .robust_image_access2(true);
        let mut pr = vk::PhysicalDevicePipelineRobustnessFeaturesEXT::default()
            .pipeline_robustness(true);
        let mut max_reconv = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default()
            .shader_maximal_reconvergence(true);
        let mut quad_ctrl =
            vk::PhysicalDeviceShaderQuadControlFeaturesKHR::default().shader_quad_control(true);
        let mut f2 = vk::PhysicalDeviceFeatures2::default()
            .features(base)
            .push_next(&mut v11)
            .push_next(&mut v12)
            .push_next(&mut v13)
            .push_next(&mut r2)
            .push_next(&mut pr);
        if maximal_reconvergence {
            names.push(vk::KHR_SHADER_MAXIMAL_RECONVERGENCE_NAME.as_ptr());
            f2 = f2.push_next(&mut max_reconv);
        }
        if quad_control {
            names.push(vk::KHR_SHADER_QUAD_CONTROL_NAME.as_ptr());
            f2 = f2.push_next(&mut quad_ctrl);
        }
        let priorities = [1.0];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities)];
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&names)
            .push_next(&mut f2);
        let device = unsafe { api.create_device(pd, &info, None) }
            .map_err(|e| preflight(format!("D3 device for {}: {e:?}", meta.name)))?;
        let pipeline_cache = gpu::PersistentPipelineCache::open(
            &device,
            gpu::PipelineCacheKey::from_props(&props),
            "gfx1036_isa_matrix_d3",
        );
        let queue = unsafe { device.get_device_queue(family, 0) };
        Ok(Self::Ready(Box::new(D3DeviceState {
            caps: gpu::SpirvExtCaps {
                maximal_reconvergence,
                quad_control,
                zero_init_workgroup_memory: v13.shader_zero_initialize_workgroup_memory == vk::TRUE,
                ..Default::default()
            },
            device_wide_robust_buffer_access: false,
            device_wide_robust_buffer_access2: false,
            pipeline_robustness_ssbo2: true,
            min_ssbo_align,
            _instance: instance,
            device,
            queue,
            family,
            memory,
            pipeline_cache,
            poisoned: false,
        })))
    }

    fn run(
        &mut self,
        job: &gpu::CorpusJob<'_>,
        full: bool,
    ) -> Result<gpu::CorpusReadback, Failure> {
        if let Self::Poisoned(reason) = self {
            return Err(submission_error(format!("D3 device poisoned: {reason}")));
        }
        if !job.images.is_empty() || !job.samplers.is_empty() {
            return Err(preflight("D3 compute device handles buffer/texel jobs only"));
        }
        let (offsets, size) = {
            let Self::Ready(state) = self else {
                unreachable!()
            };
            let align = state.min_ssbo_align;
            let mut offsets = Vec::with_capacity(job.buffers.len());
            let mut end = 0usize;
            for buffer in &job.buffers {
                offsets.push(end);
                end += buffer.len().max(align).next_multiple_of(align);
            }
            (offsets, end.max(align))
        };
        let (owned, cmd, mapped) = {
            let Self::Ready(state) = self else {
                unreachable!()
            };
            let mut owned = D3Submission::new(&state.device);
            match state.record(&mut owned, job, full, &offsets, size) {
                Ok((cmd, ptr)) => (owned, cmd, ptr),
                Err(e) => {
                    drop(owned);
                    if e == vk::Result::ERROR_DEVICE_LOST {
                        if let Self::Ready(state) = self {
                            state.poisoned = true;
                        }
                        *self = Self::Poisoned(format!("D3 record: {e:?}"));
                    }
                    return Err(submission_error(format!("D3 submission: {e:?}")));
                }
            }
        };
        let guard = D3InFlightGuard::arm(self, owned);
        let cmds = [cmd];
        let submit_res = unsafe {
            guard.state().device.queue_submit(
                guard.state().queue,
                &[vk::SubmitInfo::default().command_buffers(&cmds)],
                guard.submission().fence,
            )
        };
        if let Err(e) = submit_res {
            let detail = format!("D3 queue_submit (poisoned): {e:?}");
            if e == vk::Result::ERROR_DEVICE_LOST {
                guard.retire_device_lost(detail.clone());
            } else {
                guard.quarantine(detail.clone());
            }
            return Err(submission_error(detail));
        }
        let wait_res = unsafe {
            guard.state().device.wait_for_fences(
                &[guard.submission().fence],
                true,
                gpu::FENCE_TIMEOUT_NS,
            )
        };
        if let Err(e) = wait_res {
            let detail = format!("wait: D3 {e:?}");
            if e == vk::Result::ERROR_DEVICE_LOST {
                guard.retire_device_lost(detail.clone());
            } else {
                guard.quarantine(detail.clone());
            }
            return Err(submission_error(detail));
        }
        let bytes = unsafe { std::slice::from_raw_parts(mapped, size) };
        let readback = gpu::CorpusReadback {
            buffers: job
                .buffers
                .iter()
                .zip(offsets)
                .map(|(b, start)| bytes[start..start + b.len()].to_vec())
                .collect(),
            images: Vec::new(),
        };
        guard
            .state()
            .pipeline_cache
            .maybe_flush_periodic(&guard.state().device);
        guard.retire_ok();
        Ok(readback)
    }
}

impl D3DeviceState {
    fn allocate_host(&self, req: vk::MemoryRequirements) -> Result<vk::DeviceMemory, vk::Result> {
        let want =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let ty = (0..self.memory.memory_type_count)
            .find(|&n| {
                req.memory_type_bits & (1 << n) != 0
                    && self.memory.memory_types[n as usize]
                        .property_flags
                        .contains(want)
            })
            .ok_or(vk::Result::ERROR_FEATURE_NOT_PRESENT)?;
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(ty)
            .push_next(&mut flags);
        unsafe { self.device.allocate_memory(&info, None) }
    }

    fn record(
        &self,
        o: &mut D3Submission,
        job: &gpu::CorpusJob<'_>,
        full: bool,
        offsets: &[usize],
        size: usize,
    ) -> Result<(vk::CommandBuffer, *const u8), vk::Result> {
        let d = &self.device;
        unsafe {
            let usage = vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                | vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
                | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER;
            o.buffer = d.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size as u64)
                    .usage(usage),
                None,
            )?;
            o.memory = self.allocate_host(d.get_buffer_memory_requirements(o.buffer))?;
            d.bind_buffer_memory(o.buffer, o.memory, 0)?;
            let ptr = d
                .map_memory(o.memory, 0, size as u64, vk::MemoryMapFlags::empty())?
                .cast::<u8>();
            std::ptr::write_bytes(ptr, 0, size);
            let base = d.get_buffer_device_address(
                &vk::BufferDeviceAddressInfo::default().buffer(o.buffer),
            );
            let address =
                |idx: usize, offset: u64| (base + offsets[idx] as u64 + offset).to_le_bytes();
            let bytes = std::slice::from_raw_parts_mut(ptr, size);
            for (b, &at) in job.buffers.iter().zip(offsets) {
                bytes[at..at + b.len()].copy_from_slice(b);
            }
            for p in &job.ptrs {
                let at = offsets[p.buf] + p.at;
                bytes[at..at + 8].copy_from_slice(&address(p.target, p.offset));
                if let Some(n) = p.size {
                    bytes[at + 8..at + 12].copy_from_slice(&n.to_le_bytes());
                }
            }
            let mut push = job.push;
            for &(at, idx, offset) in &job.push_ptrs {
                push[at..at + 8].copy_from_slice(&address(idx, offset));
            }
            let set = self.pipeline(o, job, offsets, full)?;
            o.pool = d.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(self.family),
                None,
            )?;
            o.fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(o.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0];
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, o.pipeline);
            if let Some(set0) = set {
                d.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    o.layout,
                    0,
                    &[set0],
                    &[],
                );
            }
            d.cmd_push_constants(cmd, o.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            d.cmd_dispatch(cmd, job.groups[0], job.groups[1], job.groups[2]);
            let host = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&host));
            d.end_command_buffer(cmd)?;
            Ok((cmd, ptr.cast_const()))
        }
    }

    fn pipeline(
        &self,
        o: &mut D3Submission,
        job: &gpu::CorpusJob<'_>,
        offsets: &[usize],
        full: bool,
    ) -> Result<Option<vk::DescriptorSet>, vk::Result> {
        let d = &self.device;
        let cs = vk::ShaderStageFlags::COMPUTE;
        let bindings: Vec<_> = job
            .set0
            .iter()
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b.binding)
                    .descriptor_type(b.ty)
                    .descriptor_count(b.slots.len() as u32)
                    .stage_flags(cs)
            })
            .collect();
        unsafe {
            let set = if !bindings.is_empty() {
                o.set_layout = d.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )?;
                let sizes: Vec<_> = job
                    .set0
                    .iter()
                    .map(|b| vk::DescriptorPoolSize {
                        ty: b.ty,
                        descriptor_count: b.slots.len() as u32,
                    })
                    .collect();
                o.descriptor_pool = d.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&sizes),
                    None,
                )?;
                let layouts = [o.set_layout];
                let set0 = d.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(o.descriptor_pool)
                        .set_layouts(&layouts),
                )?[0];
                for b in &job.set0 {
                    let mut buf_infos = Vec::new();
                    let mut views = Vec::new();
                    for slot in &b.slots {
                        match (*slot, b.ty) {
                            (
                                gpu::Set0Desc::Buffer { buf, offset, range },
                                vk::DescriptorType::STORAGE_BUFFER,
                            ) => {
                                buf_infos.push(vk::DescriptorBufferInfo {
                                    buffer: o.buffer,
                                    offset: offsets[buf] as u64 + offset,
                                    range,
                                });
                            }
                            (gpu::Set0Desc::Null, vk::DescriptorType::STORAGE_BUFFER) => {
                                buf_infos.push(vk::DescriptorBufferInfo {
                                    buffer: vk::Buffer::null(),
                                    offset: 0,
                                    range: vk::WHOLE_SIZE,
                                });
                            }
                            (
                                gpu::Set0Desc::Texel { buf, offset, range, format },
                                vk::DescriptorType::UNIFORM_TEXEL_BUFFER
                                | vk::DescriptorType::STORAGE_TEXEL_BUFFER,
                            ) => {
                                let v = d.create_buffer_view(
                                    &vk::BufferViewCreateInfo::default()
                                        .buffer(o.buffer)
                                        .format(format)
                                        .offset(offsets[buf] as u64 + offset)
                                        .range(range),
                                    None,
                                )?;
                                o.buffer_views.push(v);
                                views.push(v);
                            }
                            (
                                gpu::Set0Desc::Null,
                                vk::DescriptorType::UNIFORM_TEXEL_BUFFER
                                | vk::DescriptorType::STORAGE_TEXEL_BUFFER,
                            ) => {
                                views.push(vk::BufferView::null());
                            }
                            _ => return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED),
                        }
                    }
                    let mut w = vk::WriteDescriptorSet::default()
                        .dst_set(set0)
                        .dst_binding(b.binding)
                        .descriptor_type(b.ty);
                    w = if !buf_infos.is_empty() {
                        w.buffer_info(&buf_infos)
                    } else if !views.is_empty() {
                        w.texel_buffer_view(&views)
                    } else {
                        continue;
                    };
                    d.update_descriptor_sets(&[w], &[]);
                }
                Some(set0)
            } else {
                None
            };
            let set_layouts: Vec<_> = (o.set_layout != vk::DescriptorSetLayout::null())
                .then_some(o.set_layout)
                .into_iter()
                .collect();
            let push = [vk::PushConstantRange::default()
                .stage_flags(cs)
                .size(gpu::PUSH_BYTES)];
            o.layout = d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&push),
                None,
            )?;
            let words: Vec<_> = job
                .spirv
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            let module =
                d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?;
            let mut required = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(job.required_subgroup_size.unwrap());
            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(cs)
                .module(module)
                .name(c"main")
                .push_next(&mut required);
            if full {
                stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
            }
            let mut robustness = ssbo_pipeline_robustness_info();
            let info = [vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(o.layout)
                .push_next(&mut robustness)];
            let result = d.create_compute_pipelines(self.pipeline_cache.for_create(), &info, None);
            d.destroy_shader_module(module, None);
            o.pipeline = result.map_err(|(pipelines, e)| {
                for p in pipelines {
                    d.destroy_pipeline(p, None);
                }
                e
            })?[0];
            Ok(set)
        }
    }
}
