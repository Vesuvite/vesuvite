//! The programs of AMD's FSR 3.1.4 upscaler: what each module binds, its layout and its descriptor sets.
//!
//! [`InternalShaders::fsr3`] makes them once, at the first use, and never inside [`crate::cmd::CmdManager::with_guest`]: nine compilations would hold the list. Inside, [`InternalShaders::fsr3_if_made`] only looks.
//!
//! A frame leases all its sets ([`InternalShaders::lease_fsr3_frame`]), writes them ([`FrameSets::write`]), begins its work and hands them over ([`FrameSets::hand_over`]). Until then dropping them gives them all back.

use std::fmt;

use super::*;
use crate::cmd::guest::Work;
use crate::prof::BarrierSite;

/// Sets of each module: recordings with FSR in them that are not released, or still run.
const SETS: u32 = 256;

/// Size of a context's buffer for constants; each block starts at a multiple of 256, the largest alignment Vulkan lets a card ask for.
pub const CONSTANTS_BYTES: u64 = 768;
/// Where `cbSPD` begins in it; `cbFSR3Upscaler` begins at 0.
pub const SPD_AT: u64 = 256;
/// Where `cbRCAS` begins in it.
pub const RCAS_AT: u64 = 512;

/// What a binding is, as the module declares it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A block of the context's buffer.
    Constants { at: u64, len: u64 },
    /// Linear, clamped.
    Sampler,
    Sampled,
    SampledUint,
    /// The picture has this format, as the module names it.
    Storage(vk::Format),
    /// The upscaled output, written without a format.
    Output,
}

impl Kind {
    fn descriptor(self) -> vk::DescriptorType {
        match self {
            Self::Constants { .. } => vk::DescriptorType::UNIFORM_BUFFER,
            Self::Sampler => vk::DescriptorType::SAMPLER,
            Self::Sampled | Self::SampledUint => vk::DescriptorType::SAMPLED_IMAGE,
            Self::Storage(_) | Self::Output => vk::DescriptorType::STORAGE_IMAGE,
        }
    }
}

/// Number, kind, and the name in the module.
pub type Binding = (u32, Kind, &'static str);

const MAIN: Kind = Kind::Constants { at: 0, len: 160 };
const SPD: Kind = Kind::Constants { at: SPD_AT, len: 32 };
const RCAS: Kind = Kind::Constants { at: RCAS_AT, len: 16 };
const R8: Kind = Kind::Storage(vk::Format::R8_UNORM);
const RGBA8: Kind = Kind::Storage(vk::Format::R8G8B8A8_UNORM);
const R16F: Kind = Kind::Storage(vk::Format::R16_SFLOAT);
const RG16F: Kind = Kind::Storage(vk::Format::R16G16_SFLOAT);
const RGBA16F: Kind = Kind::Storage(vk::Format::R16G16B16A16_SFLOAT);
const R32F: Kind = Kind::Storage(vk::Format::R32_SFLOAT);
const RGBA32F: Kind = Kind::Storage(vk::Format::R32G32B32A32_SFLOAT);
const R32UI: Kind = Kind::Storage(vk::Format::R32_UINT);
use Kind::{Output, Sampled, SampledUint, Sampler};

/// A module, in the order of a frame; [`Self::Accumulate`] and [`Self::AccumulateSharp`] are two forms of one pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Module {
    PrepareInputs,
    LumaPyramid,
    ShadingChangePyramid,
    ShadingChange,
    PrepareReactivity,
    LumaInstability,
    Accumulate,
    AccumulateSharp,
    Rcas,
}

impl fmt::Display for Module {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl Module {
    pub const COUNT: usize = 9;
    pub const ALL: [Self; Self::COUNT] = [
        Self::PrepareInputs,
        Self::LumaPyramid,
        Self::ShadingChangePyramid,
        Self::ShadingChange,
        Self::PrepareReactivity,
        Self::LumaInstability,
        Self::Accumulate,
        Self::AccumulateSharp,
        Self::Rcas,
    ];

    /// The passes of a frame, in their order.
    pub const fn of_frame(sharpen: bool) -> &'static [Self] {
        use Module::*;
        if sharpen {
            &[PrepareInputs, LumaPyramid, ShadingChangePyramid, ShadingChange, PrepareReactivity, LumaInstability, AccumulateSharp, Rcas]
        } else {
            &[PrepareInputs, LumaPyramid, ShadingChangePyramid, ShadingChange, PrepareReactivity, LumaInstability, Accumulate]
        }
    }

    /// Its file is `fsr3/<name>.spv`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::PrepareInputs => "prepare_inputs",
            Self::LumaPyramid => "luma_pyramid",
            Self::ShadingChangePyramid => "shading_change_pyramid",
            Self::ShadingChange => "shading_change",
            Self::PrepareReactivity => "prepare_reactivity",
            Self::LumaInstability => "luma_instability",
            Self::Accumulate => "accumulate",
            Self::AccumulateSharp => "accumulate_sharp",
            Self::Rcas => "rcas",
        }
    }

    pub const fn spirv(self) -> &'static [u8] {
        match self {
            Self::PrepareInputs => include_bytes!("fsr3/prepare_inputs.spv"),
            Self::LumaPyramid => include_bytes!("fsr3/luma_pyramid.spv"),
            Self::ShadingChangePyramid => include_bytes!("fsr3/shading_change_pyramid.spv"),
            Self::ShadingChange => include_bytes!("fsr3/shading_change.spv"),
            Self::PrepareReactivity => include_bytes!("fsr3/prepare_reactivity.spv"),
            Self::LumaInstability => include_bytes!("fsr3/luma_instability.spv"),
            Self::Accumulate => include_bytes!("fsr3/accumulate.spv"),
            Self::AccumulateSharp => include_bytes!("fsr3/accumulate_sharp.spv"),
            Self::Rcas => include_bytes!("fsr3/rcas.spv"),
        }
    }

    pub const fn bindings(self) -> &'static [Binding] {
        match self {
            Self::PrepareInputs => &[
                (0, Sampled, "r_input_motion_vectors"),
                (1, Sampled, "r_input_depth"),
                (2, Sampled, "r_input_color_jittered"),
                (3, RG16F, "rw_dilated_motion_vectors"),
                (4, R32F, "rw_dilated_depth"),
                (5, R32UI, "rw_reconstructed_previous_nearest_depth"),
                (6, R16F, "rw_farthest_depth"),
                (7, R16F, "rw_current_luma"),
                (8, MAIN, "cbFSR3Upscaler"),
            ],
            Self::LumaPyramid => &[
                (0, Sampled, "r_current_luma"),
                (1, Sampled, "r_farthest_depth"),
                (2, R32UI, "rw_spd_global_atomic"),
                (3, RGBA32F, "rw_frame_info"),
                (9, RG16F, "rw_spd_mip5"),
                (10, R16F, "rw_farthest_depth_mip1"),
                (11, MAIN, "cbFSR3Upscaler"),
                (12, SPD, "cbSPD"),
            ],
            Self::ShadingChangePyramid => &[
                (0, Sampled, "r_current_luma"),
                (1, Sampled, "r_previous_luma"),
                (2, Sampled, "r_dilated_motion_vectors"),
                (3, Sampled, "r_input_exposure"),
                (4, R32UI, "rw_spd_global_atomic"),
                (5, RG16F, "rw_spd_mip0"),
                (6, RG16F, "rw_spd_mip1"),
                (7, RG16F, "rw_spd_mip2"),
                (8, RG16F, "rw_spd_mip3"),
                (9, RG16F, "rw_spd_mip4"),
                (10, RG16F, "rw_spd_mip5"),
                (11, MAIN, "cbFSR3Upscaler"),
                (12, SPD, "cbSPD"),
            ],
            Self::ShadingChange => &[
                (0, Sampled, "r_spd_mips"),
                (1, R8, "rw_shading_change"),
                (2, MAIN, "cbFSR3Upscaler"),
                (1001, Sampler, "s_LinearClamp"),
            ],
            Self::PrepareReactivity => &[
                (0, SampledUint, "r_reconstructed_previous_nearest_depth"),
                (1, Sampled, "r_dilated_motion_vectors"),
                (2, Sampled, "r_dilated_depth"),
                (3, Sampled, "r_reactive_mask"),
                (4, Sampled, "r_transparency_and_composition_mask"),
                (5, Sampled, "r_accumulation"),
                (6, Sampled, "r_shading_change"),
                (7, Sampled, "r_current_luma"),
                (8, Sampled, "r_input_exposure"),
                (9, RGBA8, "rw_dilated_reactive_masks"),
                (10, R8, "rw_new_locks"),
                (11, R8, "rw_accumulation"),
                (12, MAIN, "cbFSR3Upscaler"),
                (1001, Sampler, "s_LinearClamp"),
            ],
            Self::LumaInstability => &[
                (0, Sampled, "r_input_exposure"),
                (1, Sampled, "r_dilated_reactive_masks"),
                (2, Sampled, "r_dilated_motion_vectors"),
                (4, Sampled, "r_luma_history"),
                (6, Sampled, "r_current_luma"),
                (7, RGBA16F, "rw_luma_history"),
                (8, R16F, "rw_luma_instability"),
                (9, MAIN, "cbFSR3Upscaler"),
                (1001, Sampler, "s_LinearClamp"),
            ],
            Self::Accumulate => &[
                (0, Sampled, "r_input_exposure"),
                (1, Sampled, "r_dilated_reactive_masks"),
                (2, Sampled, "r_dilated_motion_vectors"),
                (3, Sampled, "r_internal_upscaled_color"),
                (5, Sampled, "r_farthest_depth_mip1"),
                (7, Sampled, "r_luma_instability"),
                (8, Sampled, "r_input_color_jittered"),
                (9, RGBA16F, "rw_internal_upscaled_color"),
                (10, Output, "rw_upscaled_output"),
                (11, R8, "rw_new_locks"),
                (12, MAIN, "cbFSR3Upscaler"),
                (1001, Sampler, "s_LinearClamp"),
            ],
            Self::AccumulateSharp => &[
                (0, Sampled, "r_input_exposure"),
                (1, Sampled, "r_dilated_reactive_masks"),
                (2, Sampled, "r_dilated_motion_vectors"),
                (3, Sampled, "r_internal_upscaled_color"),
                (5, Sampled, "r_farthest_depth_mip1"),
                (7, Sampled, "r_luma_instability"),
                (8, Sampled, "r_input_color_jittered"),
                (9, RGBA16F, "rw_internal_upscaled_color"),
                (11, R8, "rw_new_locks"),
                (12, MAIN, "cbFSR3Upscaler"),
                (1001, Sampler, "s_LinearClamp"),
            ],
            Self::Rcas => &[
                (0, Sampled, "r_input_exposure"),
                (1, Sampled, "r_rcas_input"),
                (2, Output, "rw_upscaled_output"),
                (3, MAIN, "cbFSR3Upscaler"),
                (4, RCAS, "cbRCAS"),
            ],
        }
    }
}

struct Pass {
    ring: DescriptorRing,
    layout: vk::PipelineLayout,
    program: Program,
}

impl Pass {
    /// Nothing made yet: null handles, which every destroy call takes.
    fn empty() -> Self {
        let ring = DescriptorRing { pool: vk::DescriptorPool::null(), set_layout: vk::DescriptorSetLayout::null(), sets: Vec::new(), leases: Mutex::default() };
        Self { ring, layout: vk::PipelineLayout::null(), program: Program::Pipeline(vk::Pipeline::null()) }
    }

    /// Where a step fails, those before it stay for [`Fsr3Programs::destroy`].
    fn make(&mut self, device: &VkDevice, module: Module) -> BackendResult<()> {
        let raw = &device.raw;
        let bindings: Vec<_> = module
            .bindings()
            .iter()
            .map(|&(number, kind, _)| vk::DescriptorSetLayoutBinding::default().binding(number).descriptor_type(kind.descriptor()).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE))
            .collect();
        // Not UPDATE_AFTER_BIND: with uniform buffers and robust access that needs one more property of the card.
        let set_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        self.ring.set_layout = unsafe { raw.create_descriptor_set_layout(&set_info, None) }.map_err(|e| vk_err("create_descriptor_set_layout", e))?;
        let sizes: Vec<_> = bindings.iter().map(|b| vk::DescriptorPoolSize { ty: b.descriptor_type, descriptor_count: SETS }).collect();
        let pool_info = vk::DescriptorPoolCreateInfo::default().max_sets(SETS).pool_sizes(&sizes);
        self.ring.pool = unsafe { raw.create_descriptor_pool(&pool_info, None) }.map_err(|e| vk_err("create_descriptor_pool", e))?;
        let layouts = [self.ring.set_layout; SETS as usize];
        let set_info = vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.ring.pool).set_layouts(&layouts);
        self.ring.sets = unsafe { raw.allocate_descriptor_sets(&set_info) }.map_err(|e| vk_err("allocate_descriptor_sets", e))?;
        self.ring.leases = Mutex::new(RingLeases::new(self.ring.sets.len()));

        let interface = ObjectInterface { sets: &[self.ring.set_layout], push: vk::PushConstantRange::default() };
        let layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(interface.sets).push_constant_ranges(interface.push_ranges());
        self.layout = unsafe { raw.create_pipeline_layout(&layout_info, None) }.map_err(|e| vk_err("create_pipeline_layout", e))?;
        self.program = create_compute_with_layout(device, module.name(), module.spirv(), self.layout, interface, false)?;
        Ok(())
    }
}

pub(crate) struct Fsr3Programs {
    /// By [`Module`].
    passes: Vec<Pass>,
    sampler: vk::Sampler,
}

impl Fsr3Programs {
    fn new(device: &VkDevice, sampler: vk::Sampler) -> BackendResult<Self> {
        let began = std::time::Instant::now();
        let mut programs = Self { passes: Vec::with_capacity(Module::COUNT), sampler };
        for module in Module::ALL {
            let mut pass = Pass::empty();
            let made = pass.make(device, module);
            programs.passes.push(pass);
            if let Err(e) = made {
                unsafe { programs.destroy(device) };
                return Err(match e {
                    BackendError::Driver { code, message } => BackendError::Driver { code, message: format!("{module}: {message}") },
                    other => other,
                });
            }
        }
        tracing::info!(target: "vesuvite_gpu_vk::shaders", programs = Module::COUNT, ms = began.elapsed().as_millis() as u64, "FSR 3.1.4: its programs are made");
        Ok(programs)
    }

    /// # Safety
    /// Called once, and the card uses none of them any more.
    unsafe fn destroy(&self, device: &VkDevice) {
        for pass in &self.passes {
            unsafe {
                device.destroy_program(pass.program);
                device.raw.destroy_pipeline_layout(pass.layout, None);
                device.raw.destroy_descriptor_pool(pass.ring.pool, None);
                device.raw.destroy_descriptor_set_layout(pass.ring.set_layout, None);
            }
        }
    }

    pub(super) fn rings(&self) -> impl Iterator<Item = &DescriptorRing> {
        self.passes.iter().map(|pass| &pass.ring)
    }
}

/// One slot of a ring, given back when dropped.
struct Lease<'a> {
    ring: &'a Mutex<RingLeases>,
    owner: u64,
    slot: u32,
}

impl<'a> Lease<'a> {
    fn take(ring: &'a Mutex<RingLeases>, owner: u64, done: &mut dyn FnMut(Signal) -> bool) -> Option<Self> {
        let slot = ring.lock().unwrap_or_else(|e| e.into_inner()).take_released(owner, done)?;
        Some(Self { ring, owner, slot })
    }

    /// The recording has it from here on, until it is released.
    fn keep(self) -> u32 {
        std::mem::ManuallyDrop::new(self).slot
    }
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        self.ring.lock().unwrap_or_else(|e| e.into_inner()).give_back(self.owner, &[self.slot]);
    }
}

type Leases<'a> = [Option<Lease<'a>>; Module::COUNT];

/// A slot from the ring of each of `modules`, or none at all and the module whose ring has none.
fn lease_each<'a>(modules: &[Module], ring: impl Fn(Module) -> &'a Mutex<RingLeases>, owner: u64, done: &mut dyn FnMut(Signal) -> bool) -> Result<Leases<'a>, Module> {
    let mut leases = [const { None }; Module::COUNT];
    for &module in modules {
        leases[module as usize] = Some(Lease::take(ring(module), owner, done).ok_or(module)?);
    }
    Ok(leases)
}

/// The sets of one frame, leased and not recorded yet. Dropping them gives all of them back.
pub(crate) struct FrameSets<'a> {
    shaders: &'a InternalShaders,
    programs: &'a Fsr3Programs,
    modules: &'static [Module],
    leases: Leases<'a>,
}

impl<'a> FrameSets<'a> {
    fn set(&self, module: Module) -> Option<vk::DescriptorSet> {
        let slot = self.leases[module as usize].as_ref()?.slot;
        Some(self.programs.passes[module as usize].ring.sets[slot as usize])
    }

    /// Writes every set of the frame. `picture` gives the view behind a name of [`Module::bindings`], in the general layout; `constants` is the context's buffer of [`CONSTANTS_BYTES`].
    pub(crate) fn write(&self, constants: vk::Buffer, mut picture: impl FnMut(Module, &'static str) -> Option<vk::ImageView>) -> BackendResult<()> {
        enum Info {
            Image([vk::DescriptorImageInfo; 1]),
            Buffer([vk::DescriptorBufferInfo; 1]),
        }
        let mut infos = Vec::with_capacity(self.modules.iter().map(|m| m.bindings().len()).sum());
        for &module in self.modules {
            let set = self.set(module).expect("every module of the frame has a lease");
            for &(number, kind, name) in module.bindings() {
                let info = match kind {
                    Kind::Constants { at, len } => Info::Buffer([vk::DescriptorBufferInfo { buffer: constants, offset: at, range: len }]),
                    Kind::Sampler => Info::Image([vk::DescriptorImageInfo::default().sampler(self.programs.sampler)]),
                    Kind::Sampled | Kind::SampledUint | Kind::Storage(_) | Kind::Output => {
                        let view = picture(module, name).ok_or_else(|| BackendError::InvalidArgument(format!("FSR: no picture for {name} of {module}")))?;
                        Info::Image([vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL)])
                    }
                };
                infos.push((set, number, kind.descriptor(), info));
            }
        }
        let writes: Vec<_> = infos
            .iter()
            .map(|(set, number, ty, info)| {
                let write = vk::WriteDescriptorSet::default().dst_set(*set).dst_binding(*number).descriptor_type(*ty);
                match info {
                    Info::Image(image) => write.image_info(image),
                    Info::Buffer(buffer) => write.buffer_info(buffer),
                }
            })
            .collect();
        unsafe { self.shaders.device.raw.update_descriptor_sets(&writes, &[]) };
        Ok(())
    }

    /// The recording that has begun keeps the sets until it is released and the card is done with it.
    pub(crate) fn hand_over(self, _begun: &Work<'_>) -> RecordedSets<'a> {
        let Self { programs, leases, .. } = self;
        let mut sets = [None; Module::COUNT];
        for ((lease, pass), set) in leases.into_iter().zip(&programs.passes).zip(&mut sets) {
            *set = lease.map(|lease| pass.ring.sets[lease.keep() as usize]);
        }
        RecordedSets { programs, sets }
    }
}

/// The sets of one frame, which its recording holds.
pub(crate) struct RecordedSets<'a> {
    programs: &'a Fsr3Programs,
    sets: [Option<vk::DescriptorSet>; Module::COUNT],
}

impl RecordedSets<'_> {
    /// Runs `module`, one of the frame's.
    pub(crate) fn run_pass(&self, work: &mut Work<'_>, module: Module, groups: [u32; 3]) {
        let pass = &self.programs.passes[module as usize];
        let set = self.sets[module as usize].unwrap_or_else(|| panic!("{module} is no pass of this frame"));
        work.dispatch(pass.program, pass.layout, set, groups);
    }
}

/// Where a barrier of a frame stands. None follows the last pass: the title's own does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Place {
    /// Ahead of the clears and constants: behind all the title did, and behind the frame before.
    Start,
    /// Between the clears and the first pass.
    Cleared,
    Passes,
}

impl Place {
    fn barrier(self) -> vk::MemoryBarrier2<'static> {
        use vk::{AccessFlags2 as Access, PipelineStageFlags2 as Stage};
        let shader = Access::SHADER_SAMPLED_READ | Access::SHADER_STORAGE_READ | Access::SHADER_STORAGE_WRITE;
        // Wide on purpose: the title leaves its masks as its pass wrote them, with no read state of their own.
        let (from, wrote, to, reaches) = match self {
            Self::Start => (Stage::ALL_COMMANDS, Access::MEMORY_WRITE, Stage::ALL_TRANSFER | Stage::COMPUTE_SHADER, Access::TRANSFER_WRITE | shader),
            Self::Cleared => (Stage::ALL_TRANSFER, Access::TRANSFER_WRITE, Stage::COMPUTE_SHADER, Access::UNIFORM_READ | shader),
            Self::Passes => (Stage::COMPUTE_SHADER, Access::SHADER_STORAGE_WRITE, Stage::COMPUTE_SHADER, shader),
        };
        vk::MemoryBarrier2::default().src_stage_mask(from).src_access_mask(wrote).dst_stage_mask(to).dst_access_mask(reaches)
    }

    pub(crate) fn record(self, work: &mut Work<'_>, site: BarrierSite) {
        work.barrier(site, &vk::DependencyInfo::default().memory_barriers(&[self.barrier()]));
    }
}

/// What `make` gave at the first call, a refusal too; that is said once.
fn made_once<T>(cell: &OnceLock<BackendResult<T>>, make: impl FnOnce() -> BackendResult<T>) -> BackendResult<&T> {
    let made = cell.get_or_init(|| make().inspect_err(|e| tracing::error!(target: "vesuvite_gpu_vk::shaders", "FSR 3.1.4 is not there: its programs could not be made: {e}")));
    made.as_ref().map_err(Clone::clone)
}

impl InternalShaders {
    /// FSR's programs, made by the first call. Never call it inside `with_guest`.
    pub(crate) fn fsr3(&self) -> BackendResult<&Fsr3Programs> {
        let gone = || BackendError::DeviceLost("FSR's programs: device shut down".into());
        let _alive = self.device.try_live_read().ok_or_else(gone)?;
        let programs = made_once(&self.fsr3, || Fsr3Programs::new(&self.device, self.linear_sampler));
        if self.torn_down.load(Ordering::Acquire) { Err(gone()) } else { programs }
    }

    /// FSR's programs if there are any; makes nothing and waits for nobody.
    pub(crate) fn fsr3_if_made(&self) -> Option<&Fsr3Programs> {
        self.fsr3.get()?.as_ref().ok()
    }

    /// The sets of one frame for the recording `owner` ([`crate::cmd::guest::Scope::lease_owner`]), or none. Waits for no submit.
    pub(crate) fn lease_fsr3_frame(&self, owner: u64, sharpen: bool) -> BackendResult<FrameSets<'_>> {
        let programs = self.fsr3_if_made().ok_or_else(|| BackendError::Unsupported("FSR's programs are not made".into()))?;
        let modules = Module::of_frame(sharpen);
        let leases = lease_each(modules, |m| &programs.passes[m as usize].ring.leases, owner, &mut |sig| self.signal_done(sig));
        let leases = leases.map_err(|module| BackendError::Other(format!("FSR: all {SETS} descriptor sets of {module} are held by recordings that were not released or still run")))?;
        Ok(FrameSets { shaders: self, programs, modules, leases })
    }

    /// Fills the cell first, so that programs being made right now are waited for and none are made later.
    ///
    /// # Safety
    /// Called once, by the teardown.
    pub(super) unsafe fn destroy_fsr3(&self) {
        if let Ok(programs) = self.fsr3.get_or_init(|| Err(BackendError::InvalidHandle("FSR's programs after the shutdown"))) {
            unsafe { programs.destroy(&self.device) };
        }
    }
}

#[cfg(test)]
mod tests;
