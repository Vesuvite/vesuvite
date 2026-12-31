//! Asks the device once, at start, what its compiler does with float operations SPIR-V leaves open ([`DriverFloats`]). The compiler's short forms rest on the answer, and it is part of every shader's key.

use std::sync::Arc;

use ash::vk;
use vesuvite_gpu_abi::{BackendError, BackendResult, DriverFloats};

mod confirm;
mod kept;
use confirm::{BOUND_S, Failed, confirmed, held_until};
pub use kept::keep_driver_answers_in;
use kept::{Answer, Asked};

use super::helpers::vk_err;
use super::{QueueKind, VkDevice};
use crate::program::Program;
use crate::shaders::create_bda_compute_pass;

const SPV: &[u8] = include_bytes!("../shaders/driver_floats.comp.spv");
/// Inputs of one dispatch and dispatches: the chosen ones of the start, or every float.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Inputs {
    Chosen,
    #[cfg_attr(not(test), expect(dead_code, reason = "the card test"))]
    Every,
}

impl Inputs {
    const LANES: u32 = 1024;

    const fn groups(self) -> u32 {
        match self {
            Self::Chosen => 4096,
            Self::Every => 32_768,
        }
    }

    const fn parts(self) -> u32 {
        match self {
            Self::Chosen => 1,
            Self::Every => 128,
        }
    }

    const fn all_groups(self) -> u32 {
        self.groups() * self.parts()
    }
}

const INPUTS: u32 = Inputs::Chosen.all_groups() * Inputs::LANES;
/// `groups`, `casts`, `halves` of the shader.
const WORDS: usize = 3;

/// Facts from the counts the shader left; a run that did not see every input proves nothing.
fn facts(which: Inputs, found: [u32; WORDS]) -> Result<DriverFloats, String> {
    let [groups, casts, halves] = found;
    if groups != which.all_groups() {
        return Err(format!("{groups} of {} groups of the check ran", which.all_groups()));
    }
    Ok(DriverFloats { int_casts: casts == 0, half_rounding: halves == 0 })
}

/// What the check makes; gone again when it is over.
struct Made<'a> {
    device: &'a VkDevice,
    raw: &'a ash::Device,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    layout: vk::PipelineLayout,
    program: Program,
    pool: vk::CommandPool,
    fence: vk::Fence,
}

impl Drop for Made<'_> {
    fn drop(&mut self) {
        unsafe {
            self.raw.destroy_fence(self.fence, None);
            self.raw.destroy_command_pool(self.pool, None);
            self.device.destroy_program(self.program);
            self.raw.destroy_pipeline_layout(self.layout, None);
            self.raw.destroy_buffer(self.buffer, None);
            self.device.free_memory(self.memory);
        }
    }
}

impl VkDevice {
    /// Runs the check on NVIDIA's own driver, the only one whose shaders take the short forms. Uses system memory alone: card memory's first allocation belongs to the title's heap. An error ends the start: the card may still work on the check.
    pub(crate) fn ask_driver_floats(self: &Arc<Self>) -> BackendResult<()> {
        // The device enables 16-bit integers wherever it has them.
        let int16 = || unsafe { self.instance.instance.get_physical_device_features(self.instance.physical_device) }.shader_int16 == vk::TRUE;
        let facts = if !(self.caps.is_nvidia && self.caps.shader_float16 && self.has_buffer_device_address && int16()) {
            tracing::info!("float conversions: this device is not asked, shaders keep the long forms");
            DriverFloats::NONE
        } else {
            self.kept_or_asked()?
        };
        if self.driver_floats.set(facts).is_err() {
            tracing::error!("float conversions: the device was asked twice, the first answer stands");
        }
        Ok(())
    }

    /// The answer kept for this card, driver and check, or the device's own, which is then kept.
    fn kept_or_asked(self: &Arc<Self>) -> BackendResult<DriverFloats> {
        let i = &self.instance;
        let check = *blake3::Hasher::new().update(SPV).update(&INPUTS.to_le_bytes()).finalize().as_bytes();
        let asked = Asked { vendor: i.vendor_id, device: i.device_id, driver: i.driver_version.clone(), pipelines: i.pipeline_cache_uuid, check };
        let folder = kept::folder();
        let kept = folder.and_then(|f| {
            asked.read(f).unwrap_or_else(|reason| {
                tracing::warn!(reason, "float conversions: the kept answer cannot be read, the device is asked again");
                None
            })
        });
        let answer = kept::settle(kept, || {
            let found = self.count_driver_floats(Inputs::Chosen)?;
            facts(Inputs::Chosen, found).map_err(Failed::Again)
        })?;
        let (facts, from) = match answer {
            Answer::Kept(facts) => (facts, "kept from an earlier start"),
            Answer::Given(facts) => {
                match folder.map(|f| asked.write(f, facts)) {
                    Some(Ok(())) => {}
                    Some(Err(reason)) => tracing::warn!(reason, "float conversions: the answer cannot be kept, the next start asks again"),
                    None => tracing::info!("float conversions: no folder for the answer was named, the next start asks again"),
                }
                (facts, "the device's own")
            }
            Answer::Open(reasons) => {
                tracing::error!(?reasons, "float conversions: the check did not run; shaders take the long forms and other keys, so this start translates them all again");
                return Ok(DriverFloats::NONE);
            }
        };
        if facts == DriverFloats::ALL {
            tracing::info!(inputs = INPUTS, from, "float conversions: the driver's own forms give the console's bits, shaders use them");
        } else {
            tracing::warn!(
                inputs = INPUTS,
                from,
                int_casts = facts.int_casts,
                half_rounding = facts.half_rounding,
                "float conversions: the driver's own forms differ from the console, shaders keep the long form where false"
            );
        }
        Ok(facts)
    }

    fn count_driver_floats(self: &Arc<Self>, which: Inputs) -> Result<[u32; WORDS], Failed> {
        let raw = &self.raw;
        let err = |what: &'static str| move |e| vk_err(what, e);
        let mut made = Made {
            device: self,
            raw,
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            layout: vk::PipelineLayout::null(),
            program: vk::Pipeline::null().into(),
            pool: vk::CommandPool::null(),
            fence: vk::Fence::null(),
        };
        let info = vk::BufferCreateInfo::default()
            .size((WORDS * 4) as u64)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
        made.buffer = unsafe { raw.create_buffer(&info, None) }.map_err(err("create_buffer"))?;
        let need = unsafe { raw.get_buffer_memory_requirements(made.buffer) };
        let types = unsafe { self.instance.instance.get_physical_device_memory_properties(self.instance.physical_device) };
        let system = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let kind = types.memory_types[..types.memory_type_count as usize]
            .iter()
            .enumerate()
            .position(|(i, t)| {
                need.memory_type_bits >> i & 1 != 0
                    && t.property_flags.contains(system)
                    && !t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .ok_or_else(|| BackendError::Unsupported("no system memory the card can write".into()))?;
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let info = vk::MemoryAllocateInfo::default().allocation_size(need.size).memory_type_index(kind as u32).push_next(&mut flags);
        made.memory = self.allocate_memory(&info, "the check of float conversions").map_err(err("allocate_memory"))?;
        unsafe { raw.bind_buffer_memory(made.buffer, made.memory, 0) }.map_err(err("bind_buffer_memory"))?;
        let words = unsafe { raw.map_memory(made.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }.map_err(err("map_memory"))?.cast::<[u32; WORDS]>();
        unsafe { words.write_volatile([0; WORDS]) };
        let address = unsafe { raw.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(made.buffer)) };
        let pass = create_bda_compute_pass(self, SPV, size_of::<[u32; 4]>() as u32)?;
        (made.layout, made.program) = (pass.layout, pass.program);
        let family = self.queue(QueueKind::Graphics).family;
        made.pool = unsafe { raw.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family), None) }.map_err(err("create_command_pool"))?;
        let info = vk::CommandBufferAllocateInfo::default().command_pool(made.pool).command_buffer_count(1);
        let cmd = unsafe { raw.allocate_command_buffers(&info) }.map_err(err("allocate_command_buffers"))?[0];
        let to_host = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ);
        unsafe {
            raw.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                .map_err(err("begin_command_buffer"))?;
            self.cmd_bind_program(cmd, vk::PipelineBindPoint::COMPUTE, made.program);
            for part in 0..which.parts() {
                let push = [address as u32, (address >> 32) as u32, part, u32::from(which == Inputs::Every)];
                raw.cmd_push_constants(cmd, made.layout, vk::ShaderStageFlags::COMPUTE, 0, &push.map(u32::to_le_bytes).concat());
                raw.cmd_dispatch(cmd, which.groups(), 1, 1);
            }
            raw.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&to_host)));
            raw.end_command_buffer(cmd).map_err(err("end_command_buffer"))?;
        }
        made.fence = unsafe { raw.create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(err("create_fence"))?;
        let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let submit = vk::SubmitInfo2::default().command_buffer_infos(&cmds);
        // The device is held with them: destroyed, it must have no children left.
        let _finished = held_until((made, Arc::clone(self)), |(made, _)| {
            let submitted = {
                let turn = self.queue_turn(QueueKind::Graphics);
                unsafe { raw.queue_submit2(turn.vk_queue(), &[submit], made.fence) }
            };
            confirmed(
                submitted,
                |ns| unsafe { raw.wait_for_fences(&[made.fence], true, ns) },
                || self.diag.is_device_lost(),
                || tracing::warn!(most_s = BOUND_S, "float conversions: the card has not finished the check yet; the start waits for it"),
            )
        })
        .map_err(|error| {
            tracing::error!(%error, "float conversions: the check is unconfirmed, so its objects and the device are left undestroyed and the start ends");
            Failed::End(error)
        })?;
        Ok(unsafe { words.read_volatile() })
    }

    /// The device's answer; asked when the backend was made.
    pub(crate) fn driver_floats(&self) -> DriverFloats {
        *self.driver_floats.get().expect("the backend asks the device before anyone reads its capabilities")
    }
}

#[cfg(test)]
mod tests {
    use super::{Inputs, facts};
    use vesuvite_gpu_abi::DriverFloats;

    #[test]
    fn one_wrong_input_costs_that_fact_alone() {
        for which in [Inputs::Chosen, Inputs::Every] {
            let of = |casts, halves| facts(which, [which.all_groups(), casts, halves]);
            assert_eq!(of(0, 0), Ok(DriverFloats::ALL));
            assert_eq!(of(1, 0), Ok(DriverFloats { int_casts: false, half_rounding: true }));
            assert_eq!(of(0, 1), Ok(DriverFloats { int_casts: true, half_rounding: false }));
        }
    }

    #[test]
    fn a_check_that_did_not_see_every_input_proves_nothing() {
        let all = Inputs::Chosen.all_groups();
        for seen in [0, 1, all - 1, all + 1] {
            assert!(facts(Inputs::Chosen, [seen, 0, 0]).is_err(), "{seen}");
        }
        assert!(facts(Inputs::Every, [0, 0, 0]).is_err(), "2^32 inputs must not look like none");
    }

    /// The proof behind the start check: every one of the 2^32 floats, with the very shader the start runs. Ask for the card first (`gpu-turn.sh time`).
    #[test]
    #[ignore = "runs 2^32 inputs on the NVIDIA card"]
    fn the_driver_converts_every_float_as_the_console_does() {
        let backend = crate::VulkanBackend::new_compile_only().expect("the NVIDIA device");
        let device = backend.test_device();
        assert_eq!(device.driver_floats(), DriverFloats::ALL, "the start check on {}", device.driver());
        let found = device.count_driver_floats(Inputs::Every).expect("the check runs");
        println!("{}: every float, {} casts and {} halves differ", device.driver(), found[1], found[2]);
        assert_eq!(facts(Inputs::Every, found), Ok(DriverFloats::ALL));
    }
}
