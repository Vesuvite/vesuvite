//! Whether compute programs are `VkPipeline`s or `VkShaderEXT` objects, decided once when the device is made: NVIDIA's driver runs neighbouring indirect dispatches one after the other while it measures them, in every command buffer in which a compute pipeline was bound, so no program should be left out.

use std::panic::Location;

use ash::vk;
use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_gpu_abi::{BackendError, BackendResult};

use super::VkDevice;
use crate::program::Program;

pub(super) const SWITCH: &str = "VSV_VK_COMPUTE_OBJECTS";

static PIPELINE_MADE: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "vk.object", "pipeline_refused").what("a compute pipeline was asked for on a device whose compute programs are shader objects; it was not made");
static PIPELINE_BINDS: FaultCounter = FaultCounter::new(FaultKind::Fault, "vk.object", "pipeline_binds")
    .what("a compute pipeline was bound on a device whose compute programs are shader objects; the indirect dispatches behind it in that command buffer may be slowed");
static FOREIGN: FaultCounter =
    FaultCounter::new(FaultKind::Count, "vk.object", "foreign_commands").what("another library recorded into our command buffers and may have bound compute pipelines there; the log names it");

/// What the choice rests on.
#[derive(Clone, Copy, Debug)]
pub(super) struct ObjectFacts {
    pub asked: bool,
    pub extension: bool,
    pub feature: bool,
    pub dynamic_rendering: bool,
    pub nvidia: bool,
    /// An object takes its buffer robustness from the device alone, so the device needs both features and each pipeline must be able to say its own.
    pub robust_buffer_access: bool,
    pub robust_buffer_access2: bool,
    pub pipeline_robustness: bool,
    /// Vulkan lets a device be robust and its sets be written after they are bound only where this is said (VUID-VkDeviceCreateInfo-robustBufferAccess-10247).
    pub robust_after_bind: bool,
    /// All sets of the title's programs lie in descriptor buffers: NVIDIA 620.85.02 reads 0 from every typed buffer in a compute shader object there; the same program as a pipeline reads right.
    pub all_in_buffers: bool,
}

/// Whether compute programs are objects; a device that was asked for them and cannot give them is refused, with what it lacks.
pub(super) fn objects_wanted(f: &ObjectFacts) -> Result<bool, &'static str> {
    if !f.asked {
        return Ok(false);
    }
    let needs = [
        (f.nvidia, "the card is not NVIDIA's; no other driver is known to stretch indirect dispatches"),
        (f.extension, "VK_EXT_shader_object is not there"),
        (f.feature, "the shaderObject feature is not there"),
        (f.dynamic_rendering, "dynamicRendering, which VK_EXT_shader_object needs, is not there"),
        (f.robust_buffer_access && f.robust_buffer_access2, "robustBufferAccess2 is not there, and an object takes it from the device alone"),
        (f.robust_after_bind, "robustBufferAccessUpdateAfterBind is not there, and an object takes its robustness from the device"),
        (f.pipeline_robustness, "pipelineRobustness is not there, so graphics pipelines could not keep today's robustness"),
        (!f.all_in_buffers, "with descriptor buffers the driver reads 0 from every typed buffer of a shader object; VSV_VK_FINAL_SET=plain has plain sets for records, VSV_VK_DESC_BUFFER=0 for all"),
    ];
    needs.iter().find(|(met, _)| !met).map_or(Ok(true), |&(_, why)| Err(why))
}

pub(super) fn robust_after_bind(instance: &ash::Instance, physical: vk::PhysicalDevice) -> bool {
    let mut props = vk::PhysicalDeviceDescriptorIndexingProperties::default();
    unsafe { instance.get_physical_device_properties2(physical, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut props)) };
    props.robust_buffer_access_update_after_bind == vk::TRUE
}

pub(super) fn parse_objects_env(val: Option<&str>) -> bool {
    val.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
}

/// The robustness a pipeline has without `robustBufferAccess`, as the driver states it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlainRobustness {
    pub storage: vk::PipelineRobustnessBufferBehaviorEXT,
    pub uniform: vk::PipelineRobustnessBufferBehaviorEXT,
    pub vertex: vk::PipelineRobustnessBufferBehaviorEXT,
}

impl PlainRobustness {
    pub(super) fn of(props: &vk::PhysicalDevicePipelineRobustnessPropertiesEXT<'_>) -> Self {
        Self {
            storage: props.default_robustness_storage_buffers,
            uniform: props.default_robustness_uniform_buffers,
            vertex: props.default_robustness_vertex_inputs,
        }
    }
}

pub(crate) struct ComputeObjects {
    pub(crate) ext: ash::ext::shader_object::Device,
    pub(crate) binary_uuid: [u8; vk::UUID_SIZE],
    pub(crate) binary_version: u32,
    /// Set when the device is robust for the objects' sake alone: each game pipeline then states these, so its code stays what it was.
    pub(crate) plain: Option<PlainRobustness>,
}

impl ComputeObjects {
    pub(super) fn load(
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        raw: &ash::Device,
        plain: Option<PlainRobustness>,
    ) -> Self {
        let mut props = vk::PhysicalDeviceShaderObjectPropertiesEXT::default();
        unsafe { instance.get_physical_device_properties2(physical, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut props)) };
        Self {
            ext: ash::ext::shader_object::Device::new(instance, raw),
            binary_uuid: props.shader_binary_uuid,
            binary_version: props.shader_binary_version,
            plain,
        }
    }
}

/// The one line that says what compute programs are and why.
pub(super) fn log_choice(objects: Option<&ComputeObjects>) {
    match objects {
        Some(o) => {
            for counter in [&PIPELINE_MADE, &PIPELINE_BINDS, &FOREIGN] {
                counter.register();
            }
            crate::pipeline::compute_objects::register_object_counters();
            tracing::info!(
            binary_uuid = %super::pipeline_binary::hex_lower(&o.binary_uuid),
            binary_version = o.binary_version,
            robust_for_objects_alone = o.plain.is_some(),
            "compute programs are shader objects"
            );
        }
        None => tracing::info!("compute programs are pipelines"),
    }
}

impl VkDevice {
    pub(crate) fn plain_robustness(&self) -> Option<PlainRobustness> {
        self.compute_objects.as_ref().and_then(|o| o.plain)
    }

    /// Whether our own compute programs are shader objects, and the title's by [`Self::makes_title_objects`].
    pub fn makes_compute_objects(&self) -> bool {
        self.compute_objects.is_some()
    }

    /// Whether the title's compute programs are shader objects.
    pub(crate) fn makes_title_objects(&self) -> bool {
        self.makes_compute_objects() && !self.binds_buffers()
    }

    fn objects(&self) -> &ComputeObjects {
        self.compute_objects.as_ref().expect("a shader object is made only by a device that has the extension")
    }

    /// Binds a program; an object and a pipeline at the compute bind point replace each other and leave descriptors, push data and all graphics state alone. None may be a compute pipeline beside shader objects.
    ///
    /// # Safety
    /// `cmd` is recording, on a queue that can run the program.
    #[track_caller]
    pub(crate) unsafe fn cmd_bind_program(&self, cmd: vk::CommandBuffer, at: vk::PipelineBindPoint, program: Program) {
        if self.makes_compute_objects() && at == vk::PipelineBindPoint::COMPUTE && matches!(program, Program::Pipeline(_)) {
            let (nth, from) = (PIPELINE_BINDS.hit(), Location::caller());
            if should_warn_pow2(nth) {
                tracing::error!(nth, ?program, %from, "vk.object: a compute pipeline was bound beside shader objects (said at each count that doubles)");
            }
            debug_assert!(false, "{program:?} bound at {from}: every compute program is a shader object on this device");
        }
        match program {
            Program::Pipeline(p) => unsafe { self.raw.cmd_bind_pipeline(cmd, at, p) },
            Program::Object(shader) => {
                debug_assert_eq!(at, vk::PipelineBindPoint::COMPUTE);
                unsafe { self.objects().ext.cmd_bind_shaders(cmd, &[vk::ShaderStageFlags::COMPUTE], &[shader]) }
            }
        }
    }

    /// Asked before a compute pipeline is made: refuses it on a device whose compute programs are shader objects.
    pub(crate) fn allow_compute_pipeline(&self, name: &str) -> BackendResult<()> {
        if !self.makes_compute_objects() {
            return Ok(());
        }
        PIPELINE_MADE.hit();
        tracing::error!(name, "vk.object: a compute pipeline was asked for beside shader objects");
        Err(BackendError::Unsupported(format!("{name}: a compute pipeline on a device whose compute programs are shader objects")))
    }

    /// Another library is about to record into a command buffer of ours; what it binds there cannot be seen.
    pub(crate) fn note_foreign_commands(&self, library: &str) {
        if self.makes_compute_objects() {
            let nth = FOREIGN.hit();
            if should_warn_pow2(nth) {
                tracing::warn!(library, nth, "vk.object: another library records into our command buffer; if it binds a compute pipeline, indirect dispatches behind it there may be slowed (said at each count that doubles)");
            }
        }
    }

    /// How many compute pipelines were bound although every compute program is a shader object; `None` on a device with pipelines.
    pub(crate) fn stray_pipeline_binds(&self) -> Option<u64> {
        self.makes_compute_objects().then(|| PIPELINE_BINDS.get())
    }

    /// # Safety
    /// Nothing recorded or running uses the program any more.
    pub(crate) unsafe fn destroy_program(&self, program: Program) {
        match program {
            Program::Pipeline(p) => unsafe { self.raw.destroy_pipeline(p, None) },
            Program::Object(shader) if shader != vk::ShaderEXT::null() => unsafe { self.objects().ext.destroy_shader(shader, None) },
            Program::Object(_) => {}
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    pub(in crate::device) const ALL: ObjectFacts = ObjectFacts {
        asked: true,
        extension: true,
        feature: true,
        dynamic_rendering: true,
        nvidia: true,
        robust_buffer_access: true,
        robust_buffer_access2: true,
        pipeline_robustness: true,
        robust_after_bind: true,
        all_in_buffers: false,
    };

    #[test]
    fn a_device_that_lacks_a_need_is_refused_by_name_and_only_when_asked() {
        assert_eq!(objects_wanted(&ALL), Ok(true));
        assert_eq!(objects_wanted(&ObjectFacts { asked: false, ..ALL }), Ok(false));
        let short = [
            (ObjectFacts { nvidia: false, ..ALL }, "NVIDIA"),
            (ObjectFacts { extension: false, ..ALL }, "VK_EXT_shader_object"),
            (ObjectFacts { feature: false, ..ALL }, "shaderObject"),
            (ObjectFacts { dynamic_rendering: false, ..ALL }, "dynamicRendering"),
            (ObjectFacts { robust_buffer_access: false, ..ALL }, "robustBufferAccess2"),
            (ObjectFacts { robust_buffer_access2: false, ..ALL }, "robustBufferAccess2"),
            (ObjectFacts { robust_after_bind: false, ..ALL }, "UpdateAfterBind"),
            (ObjectFacts { pipeline_robustness: false, ..ALL }, "pipelineRobustness"),
            (ObjectFacts { all_in_buffers: true, ..ALL }, "typed buffer"),
        ];
        for (facts, name) in short {
            let why = objects_wanted(&facts).expect_err(name);
            assert!(why.contains(name), "{why}");
            assert_eq!(objects_wanted(&ObjectFacts { asked: false, ..facts }), Ok(false));
        }
    }

    #[test]
    fn the_switch_is_off_unless_asked_for() {
        for on in ["1", "true", " On ", "yes"] {
            assert!(parse_objects_env(Some(on)), "{on}");
        }
        for off in [None, Some(""), Some("0"), Some("off"), Some("2")] {
            assert!(!parse_objects_env(off), "{off:?}");
        }
    }
}
